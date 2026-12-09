# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack native IndexScore TopK columns and scores for candidate AllGather."""

import torch
from vllm.triton_utils import tl, triton

_PAGE_SIZE = 128
# Keep clamped gather offsets vectorized in the Ascend compiler at TopK=1.
_MIN_PACK_TILE = 2


@triton.jit(do_not_specialize=["num_tokens", "width", "query_len"])
def _pack_native_index_candidates_kernel(
    columns_ptr,
    scores_ptr,
    logical_ptr,
    contexts_ptr,
    output_ptr,
    num_tokens,
    width,
    query_len,
    col_head_stride,
    col_token_stride,
    col_stride,
    score_head_stride,
    score_token_stride,
    score_stride,
    logical_row_stride,
    logical_col_stride,
    context_stride,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    HAS_PAGES: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, TILE)
    if HAS_PAGES:
        read_lane = tl.minimum(lane, TOPK - 1)
        column = tl.load(
            columns_ptr + head * col_head_stride + token * col_token_stride + read_lane * col_stride,
            lane < TOPK,
            other=-1,
        )
        request = token // query_len
        # Keep even masked addresses inside storage: a scalarized all-masked
        # load must not form an address before an empty/native table.
        safe_column = tl.maximum(0, tl.minimum(column, width - 1))
        logical = tl.load(
            logical_ptr + request * logical_row_stride + safe_column * logical_col_stride,
            (lane < TOPK) & (column >= 0) & (column < width),
            other=-1,
        ).to(tl.int32)
        context = tl.load(contexts_ptr + request * context_stride)
        visible = tl.maximum((context + token % query_len + PAGE_SIZE) // PAGE_SIZE, 0)
        valid = (lane < TOPK) & (logical >= INIT) & (logical < visible - LOCAL)
        value = tl.load(
            scores_ptr + head * score_head_stride + token * score_token_stride + read_lane * score_stride,
            valid,
            other=-float("inf"),
        )
        selected = tl.where(valid, logical, -1).to(tl.int32)
    else:
        # An empty logical table has a null data pointer. Specialize away all
        # reads while retaining the same pair-writing kernel and output shape.
        value = tl.full((TILE,), -float("inf"), tl.float32)
        selected = tl.full((TILE,), -1, tl.int32)
    pairs = tl.join(value.to(tl.int32, bitcast=True), selected)
    offsets = tl.arange(0, 2 * TILE)
    row = head * num_tokens + token
    tl.store(output_ptr + row * (2 * TOPK) + offsets, tl.reshape(pairs, (2 * TILE,)), offsets < 2 * TOPK)


def pack_native_index_candidates(
    columns: torch.Tensor,
    scores: torch.Tensor,
    logical_ids: torch.Tensor,
    context_lens: torch.Tensor,
    query_len: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor:
    """Return int32 ``[heads, tokens, topk, 2]`` FP32-score/ID bit pairs.

    Logical IDs map compact CANN columns back to global history pages. Forced
    and invisible pages are invalidated; the merge restores forced pages once.
    Strided inputs are supported without materializing contiguous copies.
    """
    heads, tokens, topk = columns.shape
    packed = torch.empty((heads, tokens, topk, 2), dtype=torch.int32, device=columns.device)
    if heads and tokens:
        _pack_native_index_candidates_kernel[(tokens, heads)](
            columns,
            scores,
            logical_ids,
            context_lens,
            packed,
            tokens,
            logical_ids.shape[1],
            query_len,
            *columns.stride(),
            *scores.stride(),
            *logical_ids.stride(),
            context_lens.stride(0),
            init_blocks,
            local_blocks,
            _PAGE_SIZE,
            topk,
            max(_MIN_PACK_TILE, triton.next_power_of_2(topk)),
            HAS_PAGES=logical_ids.shape[1] > 0,
        )
    return packed
