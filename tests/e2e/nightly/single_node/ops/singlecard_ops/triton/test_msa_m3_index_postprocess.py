# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from datetime import timedelta
from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.minimax_m3.msa_m3 import AscendMiniMaxM3IndexerMetadataBuilder
from vllm_ascend.models.minimax_m3.ops import msa_m3_npu
from vllm_ascend.ops.triton.msa.build_index_decode_metadata import build_index_decode_metadata
from vllm_ascend.ops.triton.msa.merge_index_candidates import merge_index_candidates
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused
from vllm_ascend.ops.triton.msa.pack_native_index_candidates import pack_native_index_candidates
from vllm_ascend.ops.triton.msa.pack_scored_index_candidates import pack_scored_index_candidates
from vllm_ascend.ops.triton.msa.remap_index_slots import remap_index_slots


@pytest.mark.parametrize(
    "width,stride,query_len,n,stripe", [(0, 2, 8, 1, 1), (17, 2, 1, 2, 2), (1032, 1, 8, 1, 1), (4099, 2, 8, 2, 1)]
)
@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@torch.inference_mode()
def test_fused_index_decode_metadata_matches_torch_on_replay(width, stride, query_len, shards, rank, stripe, n):
    page_size = 128
    lengths = torch.tensor([0, 1, 128, 129, width * n * shards * page_size + 1, 131080], dtype=torch.int32)
    if stride == 1:
        lengths = lengths[1:]  # Five requests per DP at C20.
    rows = len(lengths)
    rng = torch.Generator().manual_seed(318)
    table = torch.randint(-5, 9000, (rows, width), dtype=torch.int32, generator=rng)
    table[-2] = shards * torch.arange(width) + rank
    device_table = torch.empty((rows, width * stride), device="npu", dtype=table.dtype)[:, ::stride]
    device_lengths = torch.empty(rows * stride, device="npu", dtype=lengths.dtype)[::stride]
    builder = object.__new__(AscendMiniMaxM3IndexerMetadataBuilder)
    builder.max_decode_reqs = rows
    builder.index_page_offsets = torch.arange(n, dtype=table.dtype, device="npu")
    builder.expanded_index_tables = {}
    pages, logical = (torch.empty((rows, width * n), device="npu", dtype=table.dtype) for _ in range(2))
    local_lengths = torch.empty_like(device_lengths)
    contexts = torch.empty_like(local_lengths)
    # Decode slots followed by a long Prefill suffix and graph padding. The
    # slot grid must cover the whole batch independently of the Decode rows.
    span = page_size * shards * n
    positions = torch.arange(rows * query_len + 517)
    slots = (positions // span + 7) * span + positions % span
    slots[::37] = -1
    slots = torch.cat((slots, torch.full((257,), -1))).to(torch.int64 if stride == 2 else torch.int32)
    device_slots = slots.npu()
    local_slots = torch.empty_like(device_slots, dtype=torch.int64)

    def build():
        local_table = builder._local_index_block_table(device_table)
        build_index_decode_metadata(
            local_table,
            device_lengths,
            pages,
            logical,
            local_lengths,
            contexts,
            device_slots,
            local_slots,
            query_len,
            shards,
            rank,
            stripe,
        )
        return local_table

    def check():
        # Enumerate global history pages and native blocks, independently of
        # the production compaction and slot-remapping implementations.
        expected_pages = torch.zeros((rows, width * n), dtype=table.dtype)
        expected_logical = torch.full_like(expected_pages, -1)
        expected_lengths = torch.zeros_like(lengths)
        for row, length in enumerate(lengths.tolist()):
            owned = []
            for page in range(max(0, length - 1) // page_size):
                if page // stripe % shards != rank:
                    continue
                column = page // (shards * stripe) * stripe + page % stripe
                block, offset = divmod(column, n)
                if block < width and table[row, block] >= 0:
                    owned.append((int(table[row, block]) * n + offset, page))
            if owned:
                selected = torch.tensor(owned, dtype=table.dtype)
                expected_pages[row, : len(owned)] = selected[:, 0]
                expected_logical[row, : len(owned)] = selected[:, 1]
            expected_lengths[row] = len(owned) * page_size
        expected_slots = torch.full_like(slots, -1, dtype=torch.int64)
        block, offset = slots.long() // span, slots.long() % span
        owned = (slots >= 0) & (offset // page_size % shards == rank)
        expected_slots[owned] = (
            block[owned] * n * page_size + offset[owned] // (page_size * shards) * page_size + offset[owned] % page_size
        )
        for actual, expected in (
            (pages, expected_pages),
            (logical, expected_logical),
            (local_lengths, expected_lengths),
            (contexts, lengths - query_len),
            (local_slots, expected_slots),
        ):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    device_table.copy_(table)
    device_lengths.copy_(lengths)
    local_table = build()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build()
    buffers = (
        device_table,
        local_table,
        device_lengths,
        device_slots,
        pages,
        logical,
        local_lengths,
        contexts,
        local_slots,
    )
    pointers = [buf.data_ptr() for buf in buffers]
    for length in (129, width * n * shards * page_size + 1):
        lengths.fill_(length)
        table.copy_(table.flip([1]) + 1)
        slots.copy_(torch.where(slots >= 0, slots + page_size, slots))
        device_slots.copy_(slots)
        device_table.copy_(table)
        device_lengths.copy_(lengths)
        graph.replay()
        check()
        assert [buf.data_ptr() for buf in buffers] == pointers
        assert builder._local_index_block_table(device_table).data_ptr() == local_table.data_ptr()


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize("pages_per_rank", [1, 2])
def test_indexer_dcp_group_slots_on_graph_replay(shards, rank, pages_per_rank):
    from vllm_ascend.models.minimax_m3.minimax_m3 import _scatter_index_cache
    from vllm_ascend.worker.v2.block_table import AscendBlockTables

    page = 128
    # A scheduled request has contiguous query positions. Span two slot-kernel
    # tiles and a partial third tile, including every TP2/TP4 owner.
    positions = torch.arange(2051)
    n = len(positions)
    logical_block_size = page * shards
    block_count = (n + logical_block_size - 1) // logical_block_size
    spans, widths = [logical_block_size], [block_count]
    main_ids = list(range(block_count, 0, -1))
    groups = [main_ids]
    if pages_per_rank > 1:
        spans.append(logical_block_size * pages_per_rank)
        widths.append((n + spans[-1] - 1) // spans[-1])
        groups.append(list(range(block_count + 1, block_count + 1 + widths[-1])))
    tables = AscendBlockTables(spans, 1, n + 2, widths, torch.device("npu"))
    req = torch.tensor([0], dtype=torch.int32, device="npu")
    qsl = torch.tensor([0, n], dtype=torch.int32, device="npu")
    pos = positions.npu()
    values = torch.arange(n * page).remainder(251).view(n, page).bfloat16()
    writes = values.npu()
    cache = torch.full(((max(groups[-1]) + 1) * pages_per_rank, page, page), -5, device="npu", dtype=writes.dtype)
    local_slots = torch.empty(n + 2, device="npu", dtype=torch.int64)

    def update():
        tables.append_block_ids(0, tuple(groups), True)
        tables.apply_staged_writes()

    def forward():
        bt = tables.gather_block_tables(req, 1)
        slots = tables.compute_slot_mappings(req, qsl, pos, n + 2)
        remap_index_slots(slots[-1], local_slots, shards, rank)
        _scatter_index_cache(cache, writes, local_slots[:n])
        return bt[-1], slots[0]

    update()
    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        manager_table, slots = forward()
    buffers = (manager_table, slots, local_slots, cache)
    ptrs = [x.data_ptr() for x in buffers]
    assert len(set(ptrs)) == len(ptrs)
    for _ in range(3):
        for ids in groups:
            ids.reverse()
        update()
        cache.fill_(-5)
        graph.replay()
        assert manager_table[0, : len(groups[-1])].tolist() == groups[-1]
        logical, offset = positions // page, positions % page
        ids = torch.tensor(main_ids)[logical // shards]
        expected_main = (ids * shards + logical % shards) * page + offset
        idx = torch.tensor(groups[-1])[positions // spans[-1]]
        local_page = idx * pages_per_rank + logical // shards % pages_per_rank
        expected_index = torch.where(logical % shards == rank, local_page * page + offset, -1)
        torch.testing.assert_close(slots[:n].cpu(), expected_main.to(torch.int32))
        torch.testing.assert_close(local_slots[:n].cpu(), expected_index)
        assert (slots[n:] == -1).all() and (local_slots[n:] == -1).all()
        expected = torch.full(cache.shape, -5, dtype=values.dtype)
        owned = expected_index >= 0
        expected.view(-1, page)[expected_index[owned]] = values[owned]
        assert torch.equal(cache.cpu(), expected)
        live_tables = tables.gather_block_tables(req, 1)
        live_slots = tables.slot_mappings
        assert [x.data_ptr() for x in (live_tables[-1], live_slots[0], local_slots, cache)] == ptrs


def test_sharded_native_topk_matches_global_history(monkeypatch):
    topk = 16
    if not msa_m3_npu._can_use_index_score_topk_fusion(topk):
        pytest.skip("Installed MsaIndexScore does not expose fused TopK")
    width, heads, query_len, init, local = 64, 4, 8, 2, 4
    context = torch.tensor([-query_len, 126, 20 * 128 - 3, 60 * 128 - 3], dtype=torch.int32)
    tokens = len(context) * query_len
    ids = torch.full((len(context), width), -1, dtype=torch.int32)
    table = torch.zeros_like(ids)
    lengths = torch.zeros_like(context)
    for row, length in enumerate(context.tolist()):
        owned = [j for j in range(max(0, (length + query_len - 1) // 128)) if j % 3 != 2]
        ids[row, : len(owned)] = torch.tensor(owned, dtype=torch.int32)
        table[row, : len(owned)] = (7 * ids[row, : len(owned)] + 3) % width
        lengths[row] = 128 * len(owned)
    signs = [1, 0, -1, 1]
    query = torch.zeros((tokens, heads, 128), dtype=torch.bfloat16)
    query[:, :, 0] = torch.tensor(signs)
    # The largest raw scores belong to forced blocks; head 1 ties every page.
    scores = [12 if j < init or 55 <= j < 60 else j % 4 - 3 for j in range(width)]
    kv = torch.zeros((width, 128, 128), dtype=torch.bfloat16)
    for j, score in enumerate(scores):
        kv[(7 * j + 3) % width, :, 0] = score
    native = MagicMock(wraps=msa_m3_npu._minimax_m3_index_score_topk)
    monkeypatch.setattr(msa_m3_npu, "_minimax_m3_index_score_topk", native)
    group = SimpleNamespace(world_size=1, rank_in_group=0, all_gather=lambda tensor, dim: tensor)
    monkeypatch.setattr(msa_m3_npu, "get_tp_group", lambda: group)
    indices, counts = msa_m3_npu.minimax_m3_index_decode_sharded(
        query.npu(),
        kv.npu(),
        table.npu(),
        ids.npu(),
        lengths.npu(),
        (torch.arange(len(context) + 1, dtype=torch.int32) * query_len).npu(),
        context.npu(),
        query_len,
        topk=topk,
        init_blocks=init,
        local_blocks=local,
        index_block_table=table.npu(),
    )
    native.assert_called_once()
    indices, counts = indices.cpu(), counts.cpu()
    for head, sign in enumerate(signs):
        for token in range(tokens):
            row, offset = divmod(token, query_len)
            visible = max(0, (int(context[row]) + offset + 128) // 128)
            start = max(0, visible - local)
            forced = [*range(min(init, start)), *range(start, visible)]
            history = [j for j in ids[row].tolist() if init <= j < start]
            best = sorted(history, key=lambda j: (-scores[j] * sign, j))[: topk - len(forced)]
            expected = sorted(forced + best)
            assert counts[head, token].item() == len(expected)
            assert indices[head, token].tolist() == expected + [-1] * (topk - len(expected))


def _candidate_reference(scores, table, contexts, query_len, topk, init, local):
    """Global score-desc/ID-asc oracle, independent of production ranking."""
    heads, tokens, width = scores.shape
    output = torch.full((heads, tokens, topk), -1, dtype=torch.int32)
    counts = torch.zeros((heads, tokens), dtype=torch.int32)
    for head in range(heads):
        for token in range(tokens):
            request, offset = divmod(token, query_len)
            visible = min(width, max(0, (int(contexts[request]) + offset + 128) // 128))
            ranked = []
            for page in range(visible):
                if table[request, page] < 0:
                    continue
                value = float(scores[head, token, page])
                if page < init:
                    value = 1e30
                if page >= visible - local and local:
                    value = 1e29
                ranked.append((-value, page))
            selected = sorted(page for _, page in sorted(ranked)[:topk])
            counts[head, token] = len(selected)
            output[head, token, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
    return output, counts


def _device_input(value, strided):
    if not strided:
        return value.npu()
    output = torch.empty((*value.shape[:-1], value.shape[-1] * 2), dtype=value.dtype, device="npu")[..., ::2]
    output.copy_(value)
    return output


def _owner_operands(scores, table, contexts, query_len, world, rank, topk, init, local, native, strided=False):
    """Prepare independent per-owner input data for either public packing entry."""
    local_scores = scores[..., rank::world].contiguous()
    owned = torch.arange(scores.shape[-1], dtype=torch.int32)[rank::world].expand(len(contexts), -1).clone()
    local_table = table[:, rank::world]
    visible = (contexts.repeat_interleave(query_len) + torch.arange(scores.shape[1]) % query_len + 1).clamp_min(0)
    if native:
        owned[local_table < 0] = -1
        mapping = owned.repeat_interleave(query_len, dim=0)
        valid = (mapping >= 0) & (mapping < (visible[:, None] + 127) // 128)
        raw = local_scores.masked_fill(~valid[None], -torch.inf)
        chosen = raw.argsort(dim=-1, descending=True, stable=True)[..., :topk]
        values = raw.gather(-1, chosen)
        chosen = torch.where(valid[None].expand_as(raw).gather(-1, chosen), chosen, -1)
        pad = topk - chosen.shape[-1]
        columns = torch.nn.functional.pad(chosen, (0, pad), value=-1).int()
        values = torch.nn.functional.pad(values, (0, pad), value=-torch.inf)
        return pack_native_index_candidates, (
            *[_device_input(t, strided) for t in (columns, values, owned, contexts)],
            query_len,
            init,
            local,
        )
    if strided:
        local_scores = torch.nn.functional.pad(local_scores, (0, 3), value=1e9)
    inputs = [_device_input(t, strided) for t in (local_scores, local_table.repeat_interleave(query_len, 0), visible)]
    return pack_scored_index_candidates, (*inputs, world, rank, topk, init, local)


@pytest.mark.parametrize(
    "world,width,query_len,init,local",
    [
        (2, 0, 8, 0, 0),
        (2, 263, 8, 2, 4),
        (4, 263, 8, 2, 4),
        (4, 17, 8, 14, 4),
        (2, 2051, 8, 0, 0),
    ],
)
@pytest.mark.parametrize("native", [False, True])
def test_candidate_operators_match_global_torch_and_replay(world, width, query_len, init, local, native):
    heads, topk = 4, 16
    contexts = torch.tensor([-query_len, 126, world * width * 128 - query_len], dtype=torch.int32)
    tokens, pages = len(contexts) * query_len, world * width
    scores = (torch.arange(heads * tokens * pages).remainder(7) - 3).view(heads, tokens, pages).float()
    if world == 2:
        scores.mul_(torch.finfo(torch.float32).eps).add_(1)  # Adjacent FP32 values must keep their exact order.
    table = torch.ones((len(contexts), pages), dtype=torch.int32)
    if pages > init + local + 6:
        table[:, init + 5] = -1
    expected, expected_counts = _candidate_reference(scores, table, contexts, query_len, topk, init, local)
    strided = world == 2
    operands = [
        _owner_operands(scores, table, contexts, query_len, world, rank, topk, init, local, native, strided)
        for rank in range(world)
    ]
    device_contexts = _device_input(contexts, strided)
    forcing = (init, local) if native else (0, 0)

    def run():
        payload = _device_input(torch.cat([op(*args) for op, args in operands]), strided)
        return payload, [
            merge_index_candidates(payload, device_contexts, query_len, world, rank, *forcing) for rank in range(world)
        ]

    payload, outputs = run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        payload, outputs = run()
    buffers = [
        payload,
        device_contexts,
        *[t for pair in outputs for t in pair],
        *[t for _, args in operands for t in args if isinstance(t, torch.Tensor)],
    ]
    pointers = [t.data_ptr() for t in buffers]
    for step in range(2):
        if step:
            scores.neg_()
            contexts[-1] -= 128
            expected, expected_counts = _candidate_reference(scores, table, contexts, query_len, topk, init, local)
            for rank, (_, args) in enumerate(operands):
                _, updated = _owner_operands(
                    scores, table, contexts, query_len, world, rank, topk, init, local, native, strided
                )
                for old, new in zip(args, updated):
                    if isinstance(old, torch.Tensor):
                        old.copy_(new)
            device_contexts.copy_(contexts)
        graph.replay()
        assert pointers == [t.data_ptr() for t in buffers]
        for rank, (output, counts) in enumerate(outputs):
            start = rank * heads // world
            local_heads = max(1, (rank + 1) * heads // world - start)
            torch.testing.assert_close(output.cpu(), expected[start : start + local_heads], rtol=0, atol=0)
            torch.testing.assert_close(counts.cpu(), expected_counts[start : start + local_heads], rtol=0, atol=0)


@pytest.mark.skipif("WORLD_SIZE" not in os.environ, reason="Run with torchrun on TP2/TP4 NPUs")
def test_index_candidates_real_tp_allgather():
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("hccl", timeout=timedelta(minutes=5))
    try:
        heads, query_len, topk, pages = 4, 8, 16, 64
        contexts = torch.tensor([pages * 128 - query_len], dtype=torch.int32)
        patterns = torch.stack(
            (torch.zeros(pages), torch.arange(pages), -torch.arange(pages), torch.arange(pages) % 3)
        ).float()
        scores = patterns[:, None].expand(heads, query_len, pages).contiguous()
        table = torch.ones((1, pages), dtype=torch.int32)
        for init, local in ((0, 1), (14, 4)):
            expected, counts = _candidate_reference(scores, table, contexts, query_len, topk, init, local)
            for native in (False, True):
                op, args = _owner_operands(scores, table, contexts, query_len, world, rank, topk, init, local, native)
                payload = op(*args)
                gathered = [torch.empty_like(payload) for _ in range(world)]
                torch.distributed.all_gather(gathered, payload)
                output, actual_counts = merge_index_candidates(
                    torch.cat(gathered), contexts.npu(), query_len, world, rank, *((init, local) if native else (0, 0))
                )
                start, size = rank * heads // world, max(1, heads // world)
                torch.testing.assert_close(output.cpu(), expected[start : start + size], rtol=0, atol=0)
                torch.testing.assert_close(actual_counts.cpu(), counts[start : start + size], rtol=0, atol=0)
                assert all(len(set(row.tolist())) == topk for row in output.cpu().flatten(0, 1))
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("shape", [(0, 0, 0), (0, 3, 32), (4, 0, 32), (4, 0, 0)])
def test_empty_shape(shape: tuple[int, int, int]) -> None:
    score = torch.empty(shape, dtype=torch.float32, device="npu")
    context = torch.zeros(shape[1], dtype=torch.int32, device="npu")
    indices, counts = index_decode_topk_fused(score, context, 1, 16, shape[-1])
    assert indices.shape == (*shape[:2], 16)
    assert counts.shape == shape[:2]
    assert indices.dtype == counts.dtype == torch.int32
    assert indices.device == counts.device == score.device


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("width", [0, 32])
def test_zero_logical_blocks(width: int) -> None:
    score = torch.empty((4, 8, width), dtype=torch.float32, device="npu")
    context = torch.zeros(8, dtype=torch.int32, device="npu")
    indices, counts = index_decode_topk_fused(score, context, 1, 16, 0)
    assert torch.all(indices == -1)
    assert torch.all(counts == 0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "change,message",
    [
        ({"score_shape": (2, 32)}, "float32 tensor"),
        ({"score_dtype": torch.float16}, "float32 tensor"),
        ({"context_shape": (1, 2)}, "context length"),
        ({"context_dtype": torch.float32}, "context length"),
        ({"context_device": "cpu"}, "same device"),
        ({"decode_query_len": 0}, "Decode tokens"),
        ({"decode_query_len": -1}, "Decode tokens"),
        ({"decode_query_len": 2}, "Decode tokens"),
        ({"context_shape": (0,)}, "Decode tokens"),
        ({"logical_block_count": -1}, "logical block count"),
        ({"logical_block_count": 33}, "logical block count"),
        ({"topk": 0}, "logical block count"),
        ({"topk": -1}, "logical block count"),
        ({"init_blocks": -1}, "non-negative"),
        ({"local_blocks": -1}, "non-negative"),
    ],
)
def test_invalid_inputs(change: dict, message: str) -> None:
    options = dict(change)
    score = torch.empty(
        options.pop("score_shape", (4, 2, 32)),
        dtype=options.pop("score_dtype", torch.float32),
        device="npu",
    )
    context = torch.zeros(
        options.pop("context_shape", (2,)),
        dtype=options.pop("context_dtype", torch.int32),
        device=options.pop("context_device", "npu"),
    )
    kwargs: dict[str, Any] = dict(decode_query_len=1, topk=16, logical_block_count=32, init_blocks=0, local_blocks=1)
    kwargs.update(options)
    with pytest.raises(ValueError, match=message):
        index_decode_topk_fused(score, context, **kwargs)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "context_dtype,query_len,topk,width",
    [
        # Cover both context dtypes and query lengths at each clipping boundary.
        (torch.int32, 1, 16, 33),
        (torch.int32, 4, 32, 16),
        (torch.int64, 1, 32, 16),
        (torch.int64, 4, 16, 33),
        (torch.int32, 1, 1, 1),
        (torch.int64, 4, 1, 1),
        (torch.int64, 1, 16, 7),
        (torch.int32, 4, 16, 7),
    ],
)
def test_block_boundaries(context_dtype: torch.dtype, query_len: int, topk: int, width: int) -> None:
    context = torch.tensor([-query_len, 0, 127, 128, 255, 256, 4095], dtype=context_dtype)
    tokens = context.numel() * query_len
    reference = torch.arange(width, dtype=torch.float32).expand(4, tokens, width).contiguous()
    indices, counts = index_decode_topk_fused(reference.to("npu"), context.to("npu"), query_len, topk, width)
    indices, counts = indices.cpu(), counts.cpu()
    for query in range(tokens):
        visible = max(0, min((int(context[query // query_len]) + query % query_len) // 128 + 1, width))
        count = min(topk, visible)
        assert torch.all(counts[:, query] == count)
        expected = torch.arange(visible - 1, visible - count - 1, -1, dtype=torch.int32)
        for head in range(4):
            assert torch.equal(indices[head, query, :count], expected)
            assert torch.all(indices[head, query, count:] == -1)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 2)])
def test_decode_topk_varying_runtime_parameters(strided: bool, init_blocks: int, local_blocks: int) -> None:
    # Keep model configuration fixed while varying batch shape, widths and MTP.
    heads, topk, block_size = 4, 16, 128
    for requests, query_len, logical_blocks, width in [(1, 1, 3, 4), (3, 4, 17, 32), (2, 1, 8, 16)]:
        tokens = requests * query_len
        reference = torch.arange(heads * tokens * width, dtype=torch.float32).view(heads, tokens, width)
        context = torch.arange(requests, dtype=torch.int32) * block_size + block_size - 1
        score = reference.to("npu")
        context_npu = context.to("npu")
        if strided:
            score_storage = torch.empty((heads, tokens, width * 2), dtype=torch.float32, device="npu")
            score = score_storage[..., ::2]
            score.copy_(reference)
            context_storage = torch.empty(requests * 2, dtype=torch.int32, device="npu")
            context_npu = context_storage[::2]
            context_npu.copy_(context)

        indices, counts = index_decode_topk_fused(
            score, context_npu, query_len, topk, logical_blocks, init_blocks, local_blocks
        )
        indices, counts = indices.cpu(), counts.cpu()
        assert indices.dtype == torch.int32
        assert counts.dtype == torch.int32
        for query in range(tokens):
            visible = min((int(context[query // query_len]) + query % query_len) // block_size + 1, logical_blocks)
            expected_scores = reference[:, query, :visible].clone()
            expected_scores[:, :init_blocks] = 1.0e30
            if local_blocks:
                expected_scores[:, max(visible - local_blocks, 0) :] = 1.0e29
            valid = indices[:, query] >= 0
            assert torch.all(counts[:, query] == min(visible, topk))
            assert torch.equal(valid.sum(-1).to(torch.int32), counts[:, query])
            assert torch.all(indices[:, query][~valid] == -1)
            for head in range(heads):
                selected = indices[head, query][valid[head]].long()
                assert torch.all(selected < visible)
                assert selected.unique().numel() == selected.numel()
                # Compare scores to allow any ordering among forced-score ties.
                actual = expected_scores[head, selected].sort(descending=True).values
                expected = expected_scores[head].topk(min(visible, topk)).values
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "query_len,strided,topk,width",
    [
        # Cover the dedicated TopK-16 path and generic wide/small TopK paths.
        (1, True, 32, 2055),
        (4, True, 16, 513),
        (4, False, 3, 7),
        (1, False, 1, 0),  # Sort an empty selection with active decode tokens.
    ],
)
def test_sorted_decode_indices_match_normalized_selection(query_len: int, strided: bool, topk: int, width: int) -> None:
    context = torch.tensor([-query_len, 0, 127, 128, 255, 65535], dtype=torch.int64, device="npu")
    tokens = context.numel() * query_len
    score = torch.arange(width, dtype=torch.float32, device="npu").expand(1, tokens, width).contiguous()
    if strided:
        storage = torch.empty((1, tokens, width * 2), dtype=score.dtype, device=score.device)
        storage[..., ::2] = score
        score = storage[..., ::2]
        context_storage = torch.empty(context.numel() * 2, dtype=context.dtype, device=context.device)
        context_storage[::2] = context
        context = context_storage[::2]
    unsorted, expected_counts = index_decode_topk_fused(score, context, query_len, topk, width)
    keys = torch.where(unsorted >= 0, unsorted.to(torch.float32), float("inf"))
    ordered = keys.sort(dim=-1).values
    expected = torch.where(ordered == float("inf"), -1, ordered).to(torch.int32)
    actual, counts = index_decode_topk_fused(score, context, query_len, topk, width, sort_indices=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
    assert actual.is_contiguous() and actual.dtype == torch.int32


@pytest.mark.parametrize(
    "requests,query_len,width,context_tokens,strided",
    [
        (10, 8, 512, 65536, True),
        (1, 1, 2055, 263000, False),
        (2, 16, 17, 2047, True),
    ],
)
@pytest.mark.parametrize("context_dtype", [torch.int32, torch.int64])
def test_sorted_decode_model_shapes_and_workspace_contract(
    requests: int, query_len: int, width: int, context_tokens: int, strided: bool, context_dtype: torch.dtype
) -> None:
    # Actual C40/C80 DP8 K7 and historical C88 DP8 K3 geometry, plus maximum-context and
    # supported-width boundary cases. The oracle never calls the fused path.
    heads, topk = 1, 16
    tokens = requests * query_len
    source = torch.arange(width, dtype=torch.float32).expand(heads, tokens, width).contiguous()
    context = torch.full((requests,), context_tokens, dtype=context_dtype)
    if requests > 1:
        context[-1] = -query_len  # FULL graph padding: no visible blocks.
    expected = torch.full((heads, tokens, topk), -1, dtype=torch.int32)
    expected_counts = torch.zeros((heads, tokens), dtype=torch.int32)
    prepared = source.clone()
    for row in range(tokens):
        visible_blocks = max(0, (int(context[row // query_len]) + row % query_len + 128) // 128)
        visible = min(width, visible_blocks)
        prepared[:, row, visible:] = -torch.inf
        if visible:
            prepared[:, row, :1] = 1.0e30
            prepared[:, row, max(0, visible_blocks - 2) : visible] = 1.0e29
        count = min(topk, visible)
        if count:
            selected = prepared[0, row, :visible].topk(count).indices.sort().values.to(torch.int32)
            expected[0, row, :count] = selected
        expected_counts[:, row] = count
    score = source.npu()
    if strided:
        backing = torch.full((heads, tokens, width * 2), -99.0, device="npu")
        score = backing[..., ::2]
        score.copy_(source)
    lengths = context.npu()
    score_metadata = (score.dtype, score.shape, score.stride(), score.data_ptr())
    lengths_metadata = (lengths.dtype, lengths.shape, lengths.stride(), lengths.data_ptr())
    actual, counts = index_decode_topk_fused(score, lengths, query_len, topk, width, 1, 2, sort_indices=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), expected_counts, rtol=0, atol=0)
    assert (score.dtype, score.shape, score.stride(), score.data_ptr()) == score_metadata
    assert (lengths.dtype, lengths.shape, lengths.stride(), lengths.data_ptr()) == lengths_metadata
    torch.testing.assert_close(lengths.cpu(), context, rtol=0, atol=0)
    torch.testing.assert_close(score.cpu(), source if strided else prepared, rtol=0, atol=0)
    if strided:
        assert torch.all(backing[..., 1::2] == -99.0)


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 2)])
def test_sorted_topk_unaligned_multihead_repeated(init_blocks: int, local_blocks: int, tmp_path) -> None:
    # MiniMax M3/M3.1 select 16 blocks. Exercise an unaligned score width with
    # repeated allocations and compare both paths with an independent CPU oracle.
    import_module("vllm_ascend.ops")
    from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _sort_valid_gbsa_prefix

    heads, requests, query_len, topk, width = 4, 2, 8, 16, 33
    generator = torch.Generator().manual_seed(18426)
    lengths = torch.full((requests,), (width - 1) * 128, dtype=torch.int32, device="npu")
    expected_counts = torch.full((heads, requests * query_len), topk, dtype=torch.int32)
    for trial in range(32):
        source = torch.randn((heads, requests * query_len, width), generator=generator)
        prepared = source.clone()
        prepared[..., :init_blocks] = 1.0e30
        if local_blocks:
            prepared[..., width - local_blocks :] = 1.0e29
        expected = prepared.topk(topk, dim=-1).indices.sort(dim=-1).values.to(torch.int32)
        legacy_score, fused_score = source.npu(), source.npu()
        raw, legacy_counts = index_decode_topk_fused(
            legacy_score, lengths, query_len, topk, width, init_blocks, local_blocks
        )
        legacy = _sort_valid_gbsa_prefix(raw, legacy_counts)
        fused, fused_counts = index_decode_topk_fused(
            fused_score, lengths, query_len, topk, width, init_blocks, local_blocks, sort_indices=True
        )
        actual = {"legacy": legacy.cpu(), "fused": fused.cpu()}
        try:
            for name, ids in actual.items():
                torch.testing.assert_close(ids, expected, rtol=0, atol=0, msg=f"{name}, trial={trial}")
            torch.testing.assert_close(legacy_counts.cpu(), expected_counts, rtol=0, atol=0)
            torch.testing.assert_close(fused_counts.cpu(), expected_counts, rtol=0, atol=0)
            torch.testing.assert_close(legacy_score.cpu(), prepared, rtol=0, atol=0)
            torch.testing.assert_close(fused_score.cpu(), prepared, rtol=0, atol=0)
        except AssertionError:
            torch.save(
                dict(
                    source=source,
                    prepared=prepared,
                    expected=expected,
                    raw=raw.cpu(),
                    legacy_counts=legacy_counts.cpu(),
                    fused_counts=fused_counts.cpu(),
                    **actual,
                ),
                tmp_path / f"unaligned-topk-trial-{trial}.pt",
            )
            raise
