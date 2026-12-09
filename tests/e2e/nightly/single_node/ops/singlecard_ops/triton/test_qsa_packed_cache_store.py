# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_store_packed_key_position_rows

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")


def _cache(width, dtype, padded):
    pages, page_size = 3, 4
    block_stride = page_size * width + (37 if padded else 0)
    backing = torch.full(((pages - 1) * block_stride + page_size * width,), -7, dtype=dtype, device="npu")
    view = torch.as_strided(backing, (pages, page_size, 1, width), (block_stride, width, width, 1))
    return backing, view


def _expected(backing, cache, values, slots, sources):
    result = backing.cpu().clone()
    values = values.cpu()
    for logical_row, slot in enumerate(slots.cpu().tolist()):
        source = logical_row if sources is None else int(sources[logical_row])
        if 0 <= slot < cache.shape[0] * cache.shape[1] and 0 <= source < values.shape[0]:
            page, offset = divmod(slot, cache.shape[1])
            start = page * cache.stride(0) + offset * cache.stride(1)
            result[start : start + cache.shape[-1]] = values[source]
    return result


@pytest.mark.parametrize("position_shape", [(2, 4, 1, 3), (3, 5, 1, 3)])
def test_packed_store_rejects_mismatched_cache_pages(position_shape):
    key_cache = torch.full((3, 4, 1, 128), -7, dtype=torch.bfloat16, device="npu")
    position_cache = torch.full(position_shape, -7, dtype=torch.int64, device="npu")
    key_before, position_before = key_cache.clone(), position_cache.clone()
    slots = torch.tensor([0], dtype=torch.int64, device="npu")
    payload = torch.zeros((1, 67), dtype=torch.int32, device="npu")
    with pytest.raises(ValueError, match="share page count and page size"):
        qsa_store_packed_key_position_rows(key_cache, position_cache, slots, payload)
    torch.testing.assert_close(key_cache, key_before, rtol=0, atol=0)
    torch.testing.assert_close(position_cache, position_before, rtol=0, atol=0)


def test_packed_store_empty_payload_leaves_caches_unchanged():
    key_backing, key_cache = _cache(128, torch.bfloat16, padded=True)
    position_backing, position_cache = _cache(3, torch.int64, padded=True)
    key_before, position_before = key_backing.clone(), position_backing.clone()
    slots = torch.empty(0, dtype=torch.int64, device="npu")
    payload = torch.empty((0, 67), dtype=torch.int32, device="npu")
    qsa_store_packed_key_position_rows(key_cache, position_cache, slots, payload)
    torch.testing.assert_close(key_backing, key_before, rtol=0, atol=0)
    torch.testing.assert_close(position_backing, position_before, rtol=0, atol=0)


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("graph_mode", [False, True])
@torch.inference_mode()
def test_packed_store_preserves_bits_bounds_and_inputs(mapped, padded, graph_mode):
    rows = 9
    keys = (torch.arange(rows * 128, device="npu").reshape(rows, 128) % 97).to(torch.bfloat16)
    offsets = torch.arange(rows, dtype=torch.int64, device="npu")
    positions = torch.stack((offsets, -(2**31) + offsets, 2**31 - 1 - offsets), dim=1)
    # The ABI permits row padding while requiring a contiguous payload column.
    payload = torch.empty((rows, 73), dtype=torch.int32, device="npu")[:, :67]
    payload.copy_(torch.cat((keys.view(torch.int32), positions.to(torch.int32)), dim=1))
    # Unique valid destinations, both page boundaries and masked oversized slots.
    slots = torch.tensor([0, 3, 4, 11, -1, 12, 2**35, 7, 8], dtype=torch.int64, device="npu")
    sources = torch.tensor([8, 2, 5, 1, 4, 0, 6, -1, 2**35], device="npu") if mapped else None
    key_backing, key_cache = _cache(128, torch.bfloat16, padded)
    pos_backing, pos_cache = _cache(3, torch.int64, padded)

    def run():
        qsa_store_packed_key_position_rows(key_cache, pos_cache, slots, payload, sources)

    if graph_mode:
        for _ in range(3):
            run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()

    for repeat in range(2):
        # Replay must consume current contents at unchanged addresses and shapes.
        keys.add_(0.5)
        positions[:, 0].add_(1)
        payload.copy_(torch.cat((keys.view(torch.int32), positions.to(torch.int32)), dim=1))
        slots[0] = 9 + repeat
        if sources is not None:
            sources.copy_(sources.flip(0))
        key_backing.fill_(-7)
        pos_backing.fill_(-7)
        key_expected = _expected(key_backing, key_cache, keys, slots, sources)
        pos_expected = _expected(pos_backing, pos_cache, positions, slots, sources)
        before = [value.clone() for value in (payload, slots) + (() if sources is None else (sources,))]
        graph.replay() if graph_mode else run()
        torch.npu.synchronize()
        # Comparing the complete storage also checks untouched page padding.
        torch.testing.assert_close(key_backing.cpu(), key_expected, rtol=0, atol=0)
        torch.testing.assert_close(pos_backing.cpu(), pos_expected, rtol=0, atol=0)
        for value, snapshot in zip((payload, slots) + (() if sources is None else (sources,)), before):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
