# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remap Index K token slots to their owner-local cache."""

import torch
from vllm.triton_utils import tl, triton

_PAGE_SIZE = 128
# Bound each vector program to 256 contiguous slots.
_SLOT_TILE = 256


@triton.jit(do_not_specialize=["num_slots", "rank"])
def _remap_index_slots_kernel(
    source_ptr, output_ptr, num_slots, rank, SHARDS: tl.constexpr, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(source_ptr + offset, offset < num_slots, other=-1)
    page = slot // PAGE_SIZE
    owned = (slot >= 0) & (page % SHARDS == rank)
    local = page // SHARDS * PAGE_SIZE + slot % PAGE_SIZE
    tl.store(output_ptr + offset, tl.where(owned, local, -1), offset < num_slots)


def remap_index_slots(source: torch.Tensor, output: torch.Tensor, shards: int, rank: int) -> torch.Tensor:
    """Write owner-local slots into ``output``; preserve padding/nonowner ``-1``.

    The caller supplies equal-length, disjoint contiguous int32/int64 vectors
    on one device. Source is read-only; the caller-owned output is updated
    in place so its address remains stable through graph replay.
    """
    if source.numel():
        _remap_index_slots_kernel[(triton.cdiv(source.numel(), _SLOT_TILE),)](
            source, output, source.numel(), rank, shards, _PAGE_SIZE, _SLOT_TILE
        )
    return output
