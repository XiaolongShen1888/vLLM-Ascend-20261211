# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build owner-local Decode history and remap an entire batch's Index K slots."""

import torch
from vllm.triton_utils import tl, triton

_PAGE_SIZE = 128
_TABLE_TILE = 256
_SLOT_TILE = 256


@triton.jit(do_not_specialize=["num_rows", "width", "rank", "num_slots"])
def _build_index_decode_metadata_kernel(
    table_ptr,
    seq_lens_ptr,
    pages_ptr,
    logical_ptr,
    lengths_ptr,
    contexts_ptr,
    slots_ptr,
    local_slots_ptr,
    num_rows,
    width,
    table_row_stride,
    table_col_stride,
    seq_stride,
    num_slots,
    query_len,
    rank,
    SHARDS: tl.constexpr,
    STRIPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < num_rows:
        seq_len = tl.load(seq_lens_ptr + program * seq_stride)
        history = tl.maximum(seq_len - 1, 0) // PAGE_SIZE
        count = tl.full((), 0, tl.int32)
        for tile in range(tl.cdiv(width, TABLE_TILE)):
            cols = tile * TABLE_TILE + tl.arange(0, TABLE_TILE)
            physical = tl.load(table_ptr + program * table_row_stride + cols * table_col_stride, cols < width, -1)
            global_page = (cols // STRIPE * SHARDS + rank) * STRIPE + cols % STRIPE
            owned = (cols < width) & (global_page < history) & (physical >= 0)
            included = owned.to(tl.int32)
            prefix = count + tl.cumsum(included, 0)
            # Valid pages grow from the front in logical order; padding grows
            # from the back. Every column therefore writes a distinct slot.
            dst = tl.where(owned, prefix - 1, width - 1 - (cols - prefix))
            tl.store(pages_ptr + program * width + dst, tl.where(owned, physical, 0), cols < width)
            tl.store(logical_ptr + program * width + dst, tl.where(owned, global_page, -1), cols < width)
            count += tl.sum(included, 0)
        tl.store(lengths_ptr + program, count * PAGE_SIZE)
        tl.store(contexts_ptr + program, seq_len - query_len)
    else:
        # The slot grid covers Decode, Prefill and graph padding independently
        # of the number of active Decode rows.
        offset = (program - num_rows) * SLOT_TILE + tl.arange(0, SLOT_TILE)
        slot = tl.load(slots_ptr + offset, offset < num_slots, other=-1)
        page = slot // PAGE_SIZE
        owned = (slot >= 0) & (page % SHARDS == rank)
        local = page // SHARDS * PAGE_SIZE + slot % PAGE_SIZE
        tl.store(local_slots_ptr + offset, tl.where(owned, local, -1), offset < num_slots)


def build_index_decode_metadata(
    table: torch.Tensor,
    seq_lens: torch.Tensor,
    pages: torch.Tensor,
    logical: torch.Tensor,
    lengths: torch.Tensor,
    context_lens: torch.Tensor,
    slots: torch.Tensor,
    local_slots: torch.Tensor,
    query_len: int,
    shards: int,
    rank: int,
    stripe: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill and return caller-owned graph buffers for history, contexts and slots.

    ``table`` contains local 128-token pages (native blocks expanded when n>1).
    Inputs may have strided tables/lengths; output buffers must be contiguous.
    All slots, including a mixed batch's Prefill suffix and padding, are remapped.
    """
    outputs = (pages, logical, lengths, context_lens, local_slots)
    rows, width = table.shape
    grid = (rows + triton.cdiv(slots.numel(), _SLOT_TILE),)
    if grid[0]:
        _build_index_decode_metadata_kernel[grid](
            table,
            seq_lens,
            *outputs[:3],
            context_lens,
            slots,
            local_slots,
            rows,
            width,
            *table.stride(),
            seq_lens.stride(0),
            slots.numel(),
            query_len,
            rank,
            shards,
            stripe,
            _PAGE_SIZE,
            min(triton.next_power_of_2(width), _TABLE_TILE) if width else 1,
            _SLOT_TILE,
        )
    return outputs
