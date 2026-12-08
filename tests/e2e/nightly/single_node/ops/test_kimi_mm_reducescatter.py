# SPDX-License-Identifier: Apache-2.0
"""Exercise the A5 MIX kernel with real same-node HCCL groups."""

from dataclasses import dataclass
from datetime import timedelta
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.utils.network_utils import get_open_port

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

_M = 384
_K = 1536
_N = 7168
_NZ = 29
_UNWRITTEN = 123
_HCCL_TIMEOUT = timedelta(seconds=90)
_WORKER_TIMEOUT = 210


@dataclass
class Projection:
    weight: torch.Tensor
    x: torch.Tensor
    reference: torch.Tensor
    storage: torch.Tensor
    output: torch.Tensor


def _make_projection(rank, size, group, *, m=_M, weight_layout="dense"):
    options = {"dtype": torch.bfloat16, "device": "npu"}
    w = torch.randn((_N, _K), **options) * 0.015625
    x = torch.randn((m, _K), **options)
    packed = torch_npu.npu_format_cast(w.t().contiguous(), _NZ)
    weight = packed if weight_layout == "nz_kn" else w
    if weight_layout == "nz_nk":
        weight = torch_npu.npu_format_cast(w, _NZ)
    rows = (m + size - 1) // size
    partial = torch.mm(x, packed)
    if rows * size != m:
        partial = torch.nn.functional.pad(partial, (0, 0, 0, rows * size - m))
    reference = torch.empty((rows, _N), **options)
    dist.reduce_scatter_tensor(reference, partial, group=group)
    storage = torch.full_like(reference, _UNWRITTEN)
    # Each rank owns its output prefix. Unequal valid row counts still use
    # the same communication tile geometry and full rank-sized shard.
    return Projection(weight, x, reference, storage, storage[: rows - rank % 3 - 1])


def _run_projection(op, hcom, layer, workspace_id):
    result = op(layer.weight, hcom, layer.x, layer.output, workspace_id=workspace_id)
    assert result is not None and result.data_ptr() == layer.output.data_ptr()


def _check_output(layer, sign=1):
    rows = layer.output.size(0)
    expected = layer.reference[:rows].float() * sign
    diff = layer.output.float() - expected
    error = (diff.square().sum() / expected.square().sum()).sqrt()
    assert float(error.item()) < 0.015
    assert torch.all(layer.storage[rows:] == _UNWRITTEN).item()


def _capture(op, hcom, layers, workspace_id, stream):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        for layer in layers:
            _run_projection(op, hcom, layer, workspace_id)
    return graph


@torch.inference_mode()
def _worker(rank, size, port):
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    assert enable_custom_op(), "vLLM Ascend custom ops must load on the A5 nightly runner"
    dist.init_process_group(
        "hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size, timeout=_HCCL_TIMEOUT
    )
    try:
        group = dist.group.WORLD
        dist.barrier(device_ids=[rank])
        other = dist.new_group(list(range(size)), backend="hccl", timeout=_HCCL_TIMEOUT)
        dist.barrier(group=other, device_ids=[rank])
        hcom = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        other_hcom = other._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        op = torch.ops._C_ascend.kimi_mm_reducescatter
        torch.manual_seed(7289 + rank)
        layers = [_make_projection(rank, size, group, weight_layout=layout) for layout in ("dense", "nz_nk", "nz_kn")]
        extra_sizes = (128, 136, 256, 264, 769, 776, 4097) if size == 8 else (128, 776)
        tail_layers = [_make_projection(rank, size, group, m=m) for m in extra_sizes]
        # A separate id on the same group and the same id on another group
        # each have their own slot flags and addresses.
        lane_layer = _make_projection(rank, size, group)
        other_layer = _make_projection(rank, size, other, weight_layout="nz_kn")
        lanes = ((hcom, layers + tail_layers, 1), (hcom, [lane_layer], 2), (other_hcom, [other_layer], 1))
        for comm, seq, lane in lanes:
            for layer in seq:
                assert op(layer.weight, comm, workspace_id=lane) is None
                _run_projection(op, comm, layer, lane)
                _check_output(layer)

        valid = layers[0]
        default_out = op(valid.weight, hcom, valid.x)
        assert default_out is not None and default_out.shape == valid.reference.shape
        torch.testing.assert_close(default_out[: valid.output.size(0)], valid.output, atol=0, rtol=0)
        assert op(valid.weight, hcom, valid.x[:-1], workspace_id=1) is None
        if size == 8:
            unaligned = next(layer for layer in tail_layers if layer.x.size(0) == 769)
            full = op(unaligned.weight, hcom, unaligned.x, workspace_id=1)
            assert full is not None and full.shape == unaligned.reference.shape
            rows = full.size(0)
            valid_rows = min(rows, unaligned.x.size(0) - rank * rows)
            torch.testing.assert_close(full[: unaligned.output.size(0)], unaligned.output, atol=0, rtol=0)
            assert torch.count_nonzero(full[valid_rows:]).item() == 0
        too_many_rows = torch.empty_like(valid.reference).repeat(2, 1)
        assert op(valid.weight, hcom, valid.x, too_many_rows, workspace_id=1) is None
        # This intentionally malformed API call tests startup consensus, not
        # a divergence in the Kimi model runner.
        malformed = valid.weight.t().contiguous() if rank == 0 else valid.weight.clone()
        assert op(malformed, hcom, valid.x, workspace_id=1) is None
        assert op(valid.weight, hcom, valid.x, workspace_id=3 if rank == 0 else 4) is None
        torch.npu.synchronize()

        primary, secondary, independent = (torch.npu.Stream() for _ in range(3))
        graph = _capture(op, hcom, layers, 1, primary)
        tail_graph = _capture(op, hcom, tail_layers, 1, secondary)
        lane_graph = _capture(op, hcom, [lane_layer], 2, independent)
        other_graph = _capture(op, other_hcom, [other_layer], 1, independent)
        independent_value = torch.zeros((1024,), device="npu")
        torch.npu.synchronize()
        for replay, sign in enumerate((1, -1, 1)):
            if replay:
                for _, seq, _ in lanes:
                    for layer in seq:
                        layer.x.neg_()
                torch.npu.synchronize()
            with torch.npu.stream(primary):
                graph.replay()
            with torch.npu.stream(independent):
                independent_value.add_(1)
            # Preserve collective execution order on every rank across streams.
            # Separate workspaces isolate scratch, but do not order collectives.
            secondary.wait_stream(primary)
            with torch.npu.stream(secondary):
                tail_graph.replay()
            independent.wait_stream(secondary)
            with torch.npu.stream(independent):
                lane_graph.replay()
                other_graph.replay()
            torch.npu.synchronize()
            assert torch.all(independent_value == replay + 1).item()
            for _, seq, _ in lanes:
                for layer in seq:
                    _check_output(layer, sign=sign)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="requires Ascend A5")
@pytest.mark.parametrize("size", (2, 4, 8))
def test_kimi_mm_reducescatter(size):
    assert torch.npu.device_count() >= size, "the A5 nightly runner must expose the requested group"
    context = mp.spawn(_worker, args=(size, get_open_port()), nprocs=size, join=False)
    deadline = monotonic() + _WORKER_TIMEOUT
    try:
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail(f"the {size}-rank MIX regression timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
            process.join()
