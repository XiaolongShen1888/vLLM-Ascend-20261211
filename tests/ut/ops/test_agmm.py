# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import agmm
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.linear_op import get_parallel_op
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import AscendDeviceType


@pytest.fixture
def harness():
    group = Mock(world_size=2, rank_in_group=0)
    layer = Mock(
        custom_op=None,
        bias=None,
        skip_bias_add=False,
        return_bias=True,
        gather_output=False,
        tp_size=2,
        prefix="projection",
        requires_unquantized_input=False,
        input_size_per_partition=256,
        output_size_per_partition=8,
        weight=torch.ones(256, 8, dtype=torch.int8),
        weight_scale_fp32=torch.ones(8),
    )
    layer.quant_method.quant_method = AscendW8A8DynamicLinearMethod()
    x = torch.ones(4, 256, dtype=torch.bfloat16)
    layer.return_value = (torch.zeros(7, 8), None)
    with (
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(agmm, "get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(agmm.torch_npu, "npu_all_gather_base_mm", create=True) as mm,
        patch.object(agmm, "sp_all_gather", return_value=torch.cat([x, x])) as gather,
    ):
        mm.return_value = (torch.zeros(8, 8), None)
        yield SimpleNamespace(layer=layer, x=x, group=group, mm=mm, gather=gather)


def make_op(h):
    return agmm.SequenceParallelAllGatherMatmulOp(h.layer)


@pytest.mark.parametrize("tp", [1, 2, 3, 4, 8, 16, 32])
def test_supported_tp(harness, tp):
    h = harness
    h.layer.tp_size = h.group.world_size = tp
    assert make_op(h).enabled == (tp in (2, 4, 8))


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A5, AscendDeviceType._310P])
def test_unsupported_device(harness, device):
    with patch.object(agmm, "get_ascend_device_type", return_value=device):
        assert not make_op(harness).enabled


def test_disabled_tp_resolves_to_single_rank(harness):
    layer = harness.layer
    layer.custom_op, _, layer.tp_size = get_parallel_op(True, "model.layers.0.self_attn.qkv_proj", layer, "column")
    assert layer.tp_size == 1
    assert not make_op(harness).enabled


def test_static_guards(harness):
    h = harness
    assert make_op(h).enabled
    for obj, attr, value in (
        (h.layer, "input_size_per_partition", 255),
        (h.layer, "input_size_per_partition", 65535),
        (h.layer, "custom_op", object()),
        (h.layer, "gather_output", True),
        (h.layer, "bias", object()),
        (h.layer, "requires_unquantized_input", True),
        (agmm.torch_npu, "npu_all_gather_base_mm", None),
    ):
        with patch.object(obj, attr, value):
            assert not make_op(h).enabled, attr


def test_only_dynamic_int8_projection(harness):
    class OtherScheme(AscendW8A8DynamicLinearMethod):
        pass

    with patch.object(harness.layer, "quant_method", AscendUnquantizedLinearMethod()):
        assert not make_op(harness).enabled
    method = harness.layer.quant_method
    with patch.object(method.quant_method, "act_quant_type", torch.bfloat16):
        assert not make_op(harness).enabled
    for scheme in (None, OtherScheme(), SimpleNamespace(act_quant_type=torch.int8)):
        with patch.object(method, "quant_method", scheme):
            assert not make_op(harness).enabled


def test_runtime_guards(harness):
    h = harness
    op = make_op(h)
    assert op.can_fuse(h.x)
    for x in (h.x[0], h.x[:0], h.x[:, :128], h.x.half()):
        assert not op.can_fuse(x)
    h.layer.custom_op = op
    assert op.can_fuse(h.x)


def test_missing_inputs_stop_before_communication(harness):
    h = harness
    op = make_op(h)
    with pytest.raises(ValueError):
        agmm.SequenceParallelAllGatherMatmulOp(None)
    with pytest.raises(ValueError):
        op.run(None)
    h.gather.assert_not_called()
    h.mm.assert_not_called()


@pytest.mark.parametrize("return_bias", [False, True])
def test_column_projection_without_norm(harness, return_bias):
    h = harness
    h.layer.return_bias = return_bias
    op = make_op(h)
    h.layer.custom_op = op
    with patch.object(
        agmm.torch_npu, "npu_dynamic_quant", return_value=(h.x.to(torch.int8), torch.ones(4)), create=True
    ) as quantize:
        result = op.apply(h.x)
    quantize.assert_called_once_with(h.x, dst_type=torch.int8)
    if return_bias:
        result, bias = result
        assert bias is None
    torch.testing.assert_close(result, h.mm.return_value[0])
    h.mm.assert_called_once()
    h.gather.assert_not_called()
    h.layer.quant_method.apply.return_value = torch.zeros(7, 8)
    fallback_input = h.x.half()
    assert op.run(fallback_input, 7).shape == (7, 8)
    h.layer.assert_not_called()
    h.layer.quant_method.apply.assert_called_once()
    h.gather.assert_called_once_with(fallback_input)


def test_reloaded_weights_and_restored_communicator(harness):
    h = harness
    op = make_op(h)
    backend = h.group.device_group._get_backend.return_value
    backend.get_hccl_comm_name.side_effect = ["original", "restored"]
    data = h.x.to(torch.int8)
    scale = torch.ones(4)
    for value, comm in enumerate(("original", "restored"), start=1):
        h.layer.weight = torch.full((256, 8), value, dtype=torch.int8)
        h.layer.weight_scale_fp32 = torch.full((8,), float(value))
        y = op.run_quantized(data, scale, 7)
        assert y.shape == (7, 8)
        assert h.mm.call_args.args[0] is data
        assert h.mm.call_args.args[1] is h.layer.weight
        assert h.mm.call_args.args[2:] == (comm, 2)
        kwargs = h.mm.call_args.kwargs
        torch.testing.assert_close(kwargs["x1_scale"], scale.view(-1, 1))
        torch.testing.assert_close(kwargs["x2_scale"], h.layer.weight_scale_fp32.view(1, -1))
        assert kwargs["gather_output"] and kwargs["comm_mode"] == "aiv"
        assert kwargs["output_dtype"] == torch.bfloat16
    h.gather.assert_not_called()


def test_external_projection_fallback_gathers_once(harness):
    h = harness
    y = make_op(h).run_fallback(h.x, 7)
    assert y.shape == (7, 8)
    h.gather.assert_called_once_with(h.x)
    h.layer.assert_called_once()
    assert h.layer.call_args.args[0].shape == (7, 256)


def test_fused_failure_does_not_retry_collective(harness):
    h = harness
    op = make_op(h)
    h.mm.side_effect = RuntimeError("collective failed")
    with pytest.raises(RuntimeError, match="collective failed"):
        op.run_quantized(h.x.to(torch.int8), torch.ones(4), 7)
    h.gather.assert_not_called()
