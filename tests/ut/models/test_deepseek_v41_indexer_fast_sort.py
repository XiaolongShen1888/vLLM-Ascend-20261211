# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import indexer as indexer_mod


def _make_metadata(
    *,
    seq_lens: list[int],
    query_lens: list[int],
    max_cache_seq_len: int | None = None,
    num_actual_reqs: int | None = None,
):
    offsets = [0]
    for q in query_lens:
        offsets.append(offsets[-1] + q)
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(offsets, dtype=torch.int32),
        num_actual_reqs=len(seq_lens) if num_actual_reqs is None else num_actual_reqs,
        max_cache_seq_len=max(seq_lens) if max_cache_seq_len is None else max_cache_seq_len,
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        cache_seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        cmp_residual=None,
        max_query_len=max(query_lens, default=0),
        qli_metadata=torch.zeros(1, dtype=torch.int32),
        block_table=torch.zeros((len(seq_lens), 1), dtype=torch.int32),
    )


@pytest.mark.parametrize(
    ("seq_lens", "query_lens", "compress_ratio", "topk", "expect_fast"),
    [
        pytest.param([16], [8], 1, 8, True, id="exact-boundary-c1"),
        pytest.param([24], [8], 2, 8, True, id="exact-boundary-c2"),
        pytest.param([15], [8], 1, 8, False, id="below-boundary-c1"),
        pytest.param([23], [8], 2, 8, False, id="below-boundary-c2"),
        pytest.param([16, 10], [8, 4], 1, 8, False, id="mixed-reqs-second-below"),
        pytest.param([16, 20], [8, 4], 1, 8, True, id="mixed-reqs-both-above"),
    ],
)
def test_can_use_fast_indexer_sort_boundary(monkeypatch, seq_lens, query_lens, compress_ratio, topk, expect_fast):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    total = sum(query_lens)
    sel2d = torch.zeros((total, topk), dtype=torch.int32)
    positions = torch.arange(total, dtype=torch.int32)
    meta = _make_metadata(seq_lens=seq_lens, query_lens=query_lens)
    assert (
        indexer_mod._can_use_fast_indexer_sort(
            sel2d,
            positions,
            meta,
            topk=topk,
            compress_ratio=compress_ratio,
            uses_candidate_filter=False,
            candidate_topk_blocks=0,
            candidate_block_size=0,
        )
        is expect_fast
    )


@pytest.mark.parametrize("blocker", ["padding_rows", "capturing", "large_seq_fp32", "narrow_candidate_filter"])
def test_can_use_fast_indexer_sort_rejects_unsafe_cases(monkeypatch, blocker):
    monkeypatch.setattr(
        torch.npu,
        "is_current_stream_capturing",
        lambda: blocker == "capturing",
        raising=False,
    )
    topk = 8
    rows = 10 if blocker == "padding_rows" else 8
    sel2d = torch.zeros((rows, topk), dtype=torch.int32)
    positions = torch.arange(rows, dtype=torch.int32)
    meta = _make_metadata(
        seq_lens=[16],
        query_lens=[8],
        max_cache_seq_len=(1 << 23) if blocker == "large_seq_fp32" else 16,
    )
    assert not indexer_mod._can_use_fast_indexer_sort(
        sel2d,
        positions,
        meta,
        topk=topk,
        compress_ratio=1,
        uses_candidate_filter=(blocker == "narrow_candidate_filter"),
        candidate_topk_blocks=2,
        candidate_block_size=4,
    )


def test_select_projected_uses_fast_sort_and_writes_output_buffers(monkeypatch):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(indexer_mod, "wait_for_device_metadata", lambda *a, **k: None)

    raw = torch.tensor([[[7, 2, 5, 0]], [[6, 1, 4, 3]]], dtype=torch.int32)
    qli_mock = Mock(return_value=(raw, None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v3", qli_mock, raising=False)
    fallback_mock = Mock()
    monkeypatch.setattr(indexer_mod, "prepare_indexer_indices", fallback_mock)

    idx = indexer_mod.DeepseekV41Indexer.__new__(indexer_mod.DeepseekV41Indexer)
    idx.index_topk = 4
    idx.compress_ratio = 1
    idx.packed_cache_ops = None

    indices_out = torch.full((2, 4), -1, dtype=torch.int32)
    lengths_out = torch.zeros((2, 1), dtype=torch.int32)
    meta = _make_metadata(seq_lens=[10], query_lens=[2])
    key = torch.zeros((1, 16, 1, 64), dtype=torch.int8)
    key_scale = torch.zeros((1, 16, 1, 1), dtype=torch.float32)

    selected, _ = idx.select_projected(
        query=torch.zeros((2, 1, 64), dtype=torch.bfloat16),
        weights=torch.zeros((2, 1), dtype=torch.float32),
        positions=torch.tensor([8, 9], dtype=torch.int32),
        source_cache=(key, key_scale),
        source_metadata=meta,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=0,
        candidate_block_size=0,
        candidates=None,
        topk_lengths=lengths_out,
        indices_output=indices_out,
        quantized_query=torch.zeros((2, 1, 64), dtype=torch.int8),
        query_scale=torch.ones((2, 1), dtype=torch.float32),
    )

    fallback_mock.assert_not_called()
    assert selected is indices_out
    assert selected.tolist() == [[0, 2, 5, 7], [1, 3, 4, 6]]
    assert lengths_out.tolist() == [[4], [4]]
