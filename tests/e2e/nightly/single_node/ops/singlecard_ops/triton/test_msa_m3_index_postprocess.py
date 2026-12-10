# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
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
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused
from vllm_ascend.ops.triton.msa.remap_index_slots import remap_index_slots
from vllm_ascend.ops.triton.sharded_indexer import build_local_key_lengths, merge_packed_candidates


@pytest.mark.parametrize("topk,rows", [(16, 48), (2048, 2)])
@pytest.mark.parametrize(
    "world,owner,presorted",
    [(1, None, False), (1, 0, True), (2, None, False), (2, 1, False), (4, None, False), (4, 2, False)],
)
def test_shared_index_merge_matches_torch(topk, rows, world, owner, presorted):
    scores = torch.randn(world, rows, topk, generator=torch.Generator().manual_seed(219))
    ids = (torch.arange(topk)[None, None] * world + torch.arange(world)[:, None, None]).expand_as(scores).int().clone()
    scores[:, 0] = 0  # Exact ties use the smaller global ID.
    scores[0, 1, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    ids[-1, 1, :3] = -1
    if rows > 2:
        scores[:, 2] = -torch.inf
    if presorted:
        valid = (ids >= 0) & torch.isfinite(scores)
        order = torch.argsort(torch.where(valid, scores, -torch.inf), dim=-1, descending=True, stable=True)
        ids, scores = torch.gather(ids, -1, order), torch.gather(scores, -1, order)
    packed = torch.stack((ids, scores.view(torch.int32)), dim=-1).view(world * rows, topk, 2).npu()
    actual = merge_packed_candidates(
        packed, rows, world, topk, local_rank=owner, presorted=presorted, owner_sharded=presorted
    )
    expected = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    for row in range(rows):
        choices = sorted(
            (-float(scores[r, row, k]), int(ids[r, row, k]))
            for r in range(world)
            for k in range(topk)
            if ids[r, row, k] >= 0 and torch.isfinite(scores[r, row, k])
        )[:topk]
        selected = [value for _, value in choices]
        if owner is not None:
            selected = [value // world for value in selected if value % world == owner]
        expected[row, 0, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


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
    width, heads, query_len, init, local = 64, 4, 8, 0, 1
    context = torch.tensor([-query_len, 126, 20 * 128 - 3, 60 * 128 - 3], dtype=torch.int32)
    tokens = len(context) * query_len
    ids = torch.full((len(context), width), -1, dtype=torch.int32)
    table = torch.zeros_like(ids)
    lengths = torch.zeros_like(context)
    for row, length in enumerate(context.tolist()):
        owned = [j for j in range(max(0, (length + query_len - 1) // 128))]
        ids[row, : len(owned)] = torch.tensor(owned, dtype=torch.int32)
        table[row, : len(owned)] = (7 * ids[row, : len(owned)] + 3) % width
        lengths[row] = 128 * len(owned)
    signs = [1, -1, -1, 1]
    query = torch.zeros((tokens, heads, 128), dtype=torch.bfloat16)
    query[:, :, 0] = torch.tensor(signs)
    # Unique page scores give a dense-history oracle; TP cases cover ties.
    scores = list(range(width))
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
        lengths.npu(),
        (torch.arange(len(context) + 1, dtype=torch.int32) * query_len).npu(),
        (context + query_len).npu(),
        query_len,
        topk=topk,
        init_blocks=init,
        local_blocks=local,
        local_page_limits=((context.repeat_interleave(query_len) + torch.arange(tokens) % query_len + 128) // 128 - 1)
        .clamp_min(0)
        .int()
        .npu(),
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


@pytest.fixture(scope="module")
def native_tp_group():
    """Keep one HCCL communicator across the native layout/replay cases."""
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("hccl", timeout=timedelta(minutes=5))
    yield world, rank
    torch.npu.synchronize()
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("pages_per_block", [1, 2])
def test_native_sharded_tp_graph_replay(monkeypatch, pages_per_block, native_tp_group):
    """Real CANN/HCCL, independent page oracle, and two live graph buffers."""
    world, rank = native_tp_group
    page, heads, topk, requests = 128, 4, 16, 4
    manager_width = (72 + world * pages_per_block - 1) // (world * pages_per_block)
    width = manager_width * pages_per_block

    def gather(tensor, dim):
        output = torch.empty((world * tensor.shape[0], *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        torch.distributed.all_gather_into_tensor(output, tensor.contiguous())
        return output

    group = SimpleNamespace(world_size=world, rank_in_group=rank, all_gather=gather)
    monkeypatch.setattr(msa_m3_npu, "get_tp_group", lambda: group)
    native_topk = msa_m3_npu._minimax_m3_index_score_topk
    current_trace = [None]

    def record_native(*args, **kwargs):
        output = native_topk(*args, **kwargs)
        current_trace[0]["columns"], current_trace[0]["values"] = output
        return output

    monkeypatch.setattr(msa_m3_npu, "_minimax_m3_index_score_topk", record_native)

    def make_state(query_len):
        seqs = torch.tensor([0, 128, 129, 68 * page + 5], dtype=torch.int32)
        manager_ids = torch.arange(1, requests * manager_width + 1, dtype=torch.int32).view(requests, -1).flip(-1)
        manager_ids[0] = -1
        builder = object.__new__(AscendMiniMaxM3IndexerMetadataBuilder)
        builder.index_page_offsets = torch.arange(pages_per_block, dtype=torch.int32, device="npu")
        builder.expanded_index_tables = {}
        builder.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=requests))
        builder.block_size, builder.index_page_shards, builder.index_page_rank = page, world, rank
        manager, seq = manager_ids.npu(), seqs.npu()
        # Gather the actual per-rank cache rows, then independently recover
        # each logical page, including shared IDs, a tail page and padding.
        seq_cpu = torch.tensor([0, 128, 129, 68 * page + 5], dtype=torch.int32)
        table = builder._expand_index_block_table(manager)
        gather_ids, gathered_table = builder._build_prefill_gather_metadata(table, seq_cpu)
        physical = torch.arange((requests * manager_width + 1) * pages_per_block, device="npu")
        rebuilt = gather(physical.index_select(0, gather_ids) + rank * 100000, 0)[gathered_table.long()].cpu()
        for request, length in enumerate(seq_cpu.tolist()):
            count = (length + page - 1) // page
            expected = []
            for logical in range(count):
                owner, column = logical % world, logical // world
                block, offset = divmod(column, pages_per_block)
                expected.append(owner * 100000 + int(manager_ids[request, block]) * pages_per_block + offset)
            assert rebuilt[request, :count].tolist() == expected
            assert (gathered_table[request, count:] == 0).all()

        local_lens = torch.empty(requests, dtype=torch.int32, device="npu")
        limits = torch.empty(requests * query_len, dtype=torch.int32, device="npu")
        query = torch.zeros((requests * query_len, heads, page), dtype=torch.bfloat16, device="npu")
        cache = torch.empty(
            ((requests * manager_width + 1) * pages_per_block, page, page), dtype=query.dtype, device="npu"
        )
        starts = torch.arange(requests + 1, dtype=torch.int32, device="npu") * query_len
        signs = torch.tensor([1, 0, -1, 1], dtype=query.dtype)
        trace, meta = {}, {}

        def update(step):
            current = seqs.clone()
            current[-1] -= step * page
            ids = manager_ids.flip(-1) if step else manager_ids
            manager.copy_(ids)
            seq.copy_(current)
            sign = signs if step == 0 else -signs
            meta.update(seqs=current, signs=sign)
            query.zero_()
            query[:, :, 0].copy_(sign.npu())
            data = torch.full(cache.shape, 1000, dtype=query.dtype)
            for request, length in enumerate(current.tolist()):
                history = max(length - 1, 0) // page
                for column in range(width):
                    global_page = column * world + rank
                    if global_page < history:
                        physical = (
                            int(ids[request, column // pages_per_block]) * pages_per_block + column % pages_per_block
                        )
                        data[physical, :, 0] = global_page
                        data[physical, :, 1:] = 0
            cache.copy_(data)
            expected = torch.full((heads // world, requests * query_len, topk), -1, dtype=torch.int32)
            counts = torch.zeros(expected.shape[:-1], dtype=torch.int32)
            for head in range(heads // world):
                full_head = rank * heads // world + head
                for token in range(requests * query_len):
                    request, offset = divmod(token, query_len)
                    visible = max(0, (int(current[request]) - query_len + offset + page) // page)
                    forced = [visible - 1] if visible else []
                    ordinary = sorted(range(max(visible - 1, 0)), key=lambda p: (-float(sign[full_head]) * p, p))
                    selected = sorted(forced + ordinary[: topk - len(forced)])
                    expected[head, token, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
                    counts[head, token] = len(selected)
            limits.copy_(
                torch.tensor(
                    [
                        sum(
                            p % world == rank
                            for p in range(
                                max(
                                    0,
                                    (int(current[token // query_len]) - query_len + token % query_len + page) // page
                                    - 1,
                                )
                            )
                        )
                        for token in range(requests * query_len)
                    ],
                    dtype=torch.int32,
                ).npu()
            )
            return expected, counts

        def run():
            current_trace[0] = trace
            table = builder._expand_index_block_table(manager)
            torch.sub(seq, 1, out=local_lens)
            local_lens.clamp_min_(0).div_(page, rounding_mode="floor").mul_(page)
            build_local_key_lengths(local_lens, local_lens, world, rank, page)
            return msa_m3_npu.minimax_m3_index_decode_sharded(
                query,
                cache,
                table,
                local_lens,
                starts,
                seq,
                query_len,
                topk=topk,
                init_blocks=0,
                local_blocks=1,
                local_page_limits=limits,
            )

        def check(output, dense_expected, expected_counts):
            # Treat the native producer's tie boundary as an input contract;
            # independently rank its actual candidates by FP32 score/global ID.
            columns = gather(trace["columns"], 0).cpu().view(world, heads, requests * query_len, topk)
            values = gather(trace["values"], 0).cpu().view_as(columns)
            expected = torch.full_like(dense_expected, -1)
            for local_head in range(heads // world):
                head = rank * heads // world + local_head
                for token in range(requests * query_len):
                    request, offset = divmod(token, query_len)
                    end = int(meta["seqs"][request])
                    visible = max(0, (end - query_len + offset + page) // page)
                    history = max(end - 1, 0) // page
                    candidates = []
                    for owner in range(world):
                        owned = history // world + (history % world > owner)
                        for col, score in zip(
                            columns[owner, head, token].tolist(), values[owner, head, token].tolist()
                        ):
                            logical_page = col * world + owner
                            if 0 <= col < owned and logical_page < visible - 1 and math.isfinite(score):
                                candidates.append((-score, logical_page))
                    assert len({p for _, p in candidates}) == len(candidates)
                    forced = [visible - 1] if visible else []
                    selected = sorted(forced + [p for _, p in sorted(candidates)[: topk - len(forced)]])
                    expected[local_head, token, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
            actual = output[0].cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(output[1].cpu(), expected_counts, rtol=0, atol=0)
            # Non-tied dot products also have a unique dense-history oracle.
            for head in range(heads // world):
                if meta["signs"][rank * heads // world + head] != 0:
                    torch.testing.assert_close(actual[head], dense_expected[head], rtol=0, atol=0)

        expected, expected_counts = update(0)
        eager = run()
        check(eager, expected, expected_counts)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
        physical_table = builder._expand_index_block_table(manager)
        if pages_per_block == 1:
            assert physical_table.data_ptr() == manager.data_ptr()
        buffers = [
            manager,
            seq,
            physical_table,
            local_lens,
            limits,
            starts,
            query,
            cache,
            trace["columns"],
            trace["values"],
            *output,
        ]
        pointers = [tensor.data_ptr() for tensor in buffers]
        return SimpleNamespace(
            run=run, update=update, check=check, graph=graph, output=output, buffers=buffers, pointers=pointers
        )

    try:
        # Independent query layouts emulate target verification and draft steps.
        states = [make_state(8), make_state(1)]
        assert set(states[0].pointers).isdisjoint(states[1].pointers)
        for step in range(3):
            for state in states:
                expected, counts = state.update(step)
                state.graph.replay()
                state.check(state.output, expected, counts)
                assert [tensor.data_ptr() for tensor in state.buffers] == state.pointers
        for state in states:
            state.graph.reset()
        torch.distributed.barrier()
    finally:
        torch.npu.synchronize()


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
