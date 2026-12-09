# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select and pack exact owner-local TopK from unfused IndexScore output."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import FP32_INDEX_SENTINEL
from vllm_ascend.ops.triton.sharded_indexer import _sort_candidate_pairs

_PAGE_SIZE = 128
_SCORE_TILE = 1024


@triton.jit(do_not_specialize=["num_tokens", "width", "world", "rank"])
def _pack_scored_index_candidates_kernel(
    scores_ptr,
    table_ptr,
    visible_ptr,
    output_ptr,
    num_tokens,
    width,
    world,
    rank,
    score_width,
    table_width,
    INIT: tl.constexpr,
    LOCAL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    LOG_TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, TILE)
    visible = (tl.load(visible_ptr + token) + PAGE_SIZE - 1) // PAGE_SIZE
    values = tl.full((TILE,), -float("inf"), tl.float32)
    keys = tl.full((TILE,), SENTINEL, tl.float32)
    # Keep a bounded live set even for long histories. The running TILE best
    # contains the global TopK because TILE >= TOPK; no framework fallback is needed.
    for tile in range(tl.cdiv(width, TILE)):
        source_col = tile * TILE + col
        logical = source_col * world + rank
        physical = tl.load(table_ptr + token * table_width + source_col, source_col < width, -1)
        valid = (source_col < width) & (logical < visible) & (physical >= 0)
        incoming = tl.load(
            scores_ptr + (head * num_tokens + token) * score_width + source_col,
            valid,
            other=-float("inf"),
        )
        if INIT:
            incoming = tl.where(logical < INIT, 1.0e30, incoming)
        if LOCAL:
            # Keep the main score path's precedence: recent pages override init.
            incoming = tl.where(logical >= visible - LOCAL, 1.0e29, incoming)
        incoming = tl.where(valid, incoming, -float("inf"))
        incoming_keys = tl.where(valid, logical.to(tl.float32), SENTINEL)
        if tile == 0:
            values, keys = _sort_candidate_pairs(incoming, incoming_keys, LOG_TILE)
        else:
            combined_values = tl.reshape(tl.join(values, incoming), (2 * TILE,))
            combined_keys = tl.reshape(tl.join(keys, incoming_keys), (2 * TILE,))
            combined_values, combined_keys = _sort_candidate_pairs(combined_values, combined_keys, LOG_TILE + 1)
            values = tl.gather(combined_values, col, 0)
            keys = tl.gather(combined_keys, col, 0)
    selected = tl.where(keys < SENTINEL, keys, -1).to(tl.int32)
    pairs = tl.join(values.to(tl.int32, bitcast=True), selected)
    offsets = tl.arange(0, TILE * 2)
    tl.store(
        output_ptr + (head * num_tokens + token) * TOPK * 2 + offsets,
        tl.reshape(pairs, (TILE * 2,)),
        offsets < TOPK * 2,
    )


def pack_scored_index_candidates(
    scores: torch.Tensor,
    table: torch.Tensor,
    visible_tokens: torch.Tensor,
    world: int,
    rank: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor:
    """Mask, force, rank and pack owner-local candidates in one Triton launch.

    Scores are FP32 ``[heads, tokens, width]``; the table and causal token
    lengths have one row per query token. Ties select the smaller global ID.
    Inputs are read-only and may be strided. Missing candidates are ``(-inf, -1)``.
    """
    heads, tokens, _ = scores.shape
    width = min(table.shape[1], scores.shape[2])
    if width * world > FP32_INDEX_SENTINEL:
        raise ValueError("Logical page IDs exceed the exact FP32 sort-key range")
    packed = torch.empty((heads, tokens, topk, 2), dtype=torch.int32, device=scores.device)
    if heads and tokens:
        # Paired sorting needs dense lane storage on the Ascend compiler.
        # Normal scorer output is already contiguous, so this performs no copy.
        scores, table, visible_tokens = (t.contiguous() for t in (scores, table, visible_tokens))
        tile = triton.next_power_of_2(max(min(width, _SCORE_TILE), topk))
        _pack_scored_index_candidates_kernel[(tokens, heads)](
            scores,
            table,
            visible_tokens,
            packed,
            tokens,
            width,
            world,
            rank,
            scores.shape[-1],
            table.shape[-1],
            init_blocks,
            local_blocks,
            _PAGE_SIZE,
            topk,
            tile,
            tile.bit_length() - 1,
            float(FP32_INDEX_SENTINEL),
        )
    return packed
