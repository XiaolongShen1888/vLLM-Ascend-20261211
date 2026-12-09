# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Merge gathered Index K candidates for the destination's main attention heads."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import FP32_INDEX_SENTINEL
from vllm_ascend.ops.triton.sharded_indexer import _sort_candidate_pairs

_PAGE_SIZE = 128
_MIN_SORT_TILE = 32


@triton.jit(do_not_specialize=["num_tokens", "num_heads", "first_head", "query_len", "num_candidates"])
def _merge_index_candidates_kernel(
    packed_ptr,
    contexts_ptr,
    output_ptr,
    counts_ptr,
    num_tokens,
    num_heads,
    first_head,
    query_len,
    num_candidates,
    packed_head_stride,
    packed_token_stride,
    packed_col_stride,
    packed_pair_stride,
    context_stride,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    LOG_TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    token, local_head = tl.program_id(0), tl.program_id(1)
    head = first_head + local_head
    slot = tl.arange(0, TILE)
    candidate = tl.minimum(slot, num_candidates - 1)
    offset = (
        (candidate // TOPK * num_heads + head) * packed_head_stride
        + token * packed_token_stride
        + candidate % TOPK * packed_col_stride
    )
    logical = tl.load(packed_ptr + offset + packed_pair_stride, slot < num_candidates, -1)
    bits = tl.load(packed_ptr + offset, slot < num_candidates, 0)
    values = tl.where(logical >= 0, bits.to(tl.float32, bitcast=True), -float("inf"))
    keys = tl.where(logical >= 0, logical.to(tl.float32), SENTINEL)
    _, keys = _sort_candidate_pairs(values, keys, LOG_TILE)

    context = tl.load(contexts_ptr + token // query_len * context_stride)
    visible = tl.maximum((context + token % query_len + PAGE_SIZE) // PAGE_SIZE, 0)
    start = tl.maximum(visible - LOCAL, 0)
    # Initial and recent ranges are disjoint. If they exceed K, initial pages
    # have the score path's higher priority; there is no shape-specific path.
    prefix = tl.minimum(tl.minimum(start, INIT), TOPK)
    recent = tl.minimum(visible - start, TOPK - prefix)
    budget = TOPK - prefix - recent
    forced = tl.where(slot < budget + prefix, slot - budget, start + slot - budget - prefix)
    selected = tl.where(slot < budget, keys, forced.to(tl.float32))
    keys = tl.where((slot < TOPK) & (selected >= 0), selected, SENTINEL)
    keys = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False).reshape((TILE,))
    valid = (slot < TOPK) & (keys < SENTINEL)
    row = local_head * num_tokens + token
    tl.store(output_ptr + row * TOPK + slot, tl.where(valid, keys, -1).to(tl.int32), slot < TOPK)
    tl.store(counts_ptr + row, tl.sum(valid.to(tl.int32), 0))


def merge_index_candidates(
    packed: torch.Tensor,
    context_lens: torch.Tensor,
    query_len: int,
    world: int,
    rank: int,
    init_blocks: int,
    local_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ID-sorted TopK and valid counts from rank-major candidate pairs.

    ``packed`` is int32 ``[world * heads, tokens, topk, 2]`` containing FP32
    score bits and unique owner-local global page IDs. Ties use the smaller ID.
    Each rank receives its contiguous head interval, or one replicated head
    when there are fewer heads than ranks. Strided inputs are supported.
    """
    gathered_heads, tokens, topk, _ = packed.shape
    heads = gathered_heads // world
    first_head = rank * heads // world
    local_heads = max(1, (rank + 1) * heads // world - first_head) if heads else 0
    indices = packed.new_empty((local_heads, tokens, topk))
    counts = packed.new_empty((local_heads, tokens))
    if local_heads and tokens:
        tile = max(_MIN_SORT_TILE, triton.next_power_of_2(world * topk))
        _merge_index_candidates_kernel[(tokens, local_heads)](
            packed,
            context_lens,
            indices,
            counts,
            tokens,
            heads,
            first_head,
            query_len,
            world * topk,
            *packed.stride(),
            context_lens.stride(0),
            init_blocks,
            local_blocks,
            _PAGE_SIZE,
            topk,
            tile,
            tile.bit_length() - 1,
            float(FP32_INDEX_SENTINEL),
        )
    return indices, counts
