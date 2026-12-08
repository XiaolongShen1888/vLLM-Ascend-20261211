# SPDX-License-Identifier: Apache-2.0
"""QSA gate on real devices, including the public custom-op graph boundary."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.gate import qsa_sigmoid_mul_

# Qwen3.8-Flash-Next has 24 query heads and head_dim=256: TP8/4/2/1.
# Decode, MTP3 verification, graph padding, and chunked prefill row counts.
CASES = [
    (0, 768, 0),
    (1, 768, 1),
    (4, 768, 0),
    (4, 768, 3),
    (17, 768, 16),
    (127, 768, 126),
    (128, 768, 128),
    (129, 768, 128),
    (4096, 768, 4093),
    (4, 1536, 4),
    (129, 1536, 128),
    (4, 3072, 4),
    (129, 3072, 128),
    (4, 6144, 4),
    (129, 6144, 128),
    (3, 0, 0),
]
TOLERANCES = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def assert_gate_close(actual, expected):
    if actual.numel() == 0:
        return
    rtol, atol, maximum = TOLERANCES[actual.dtype]
    error = (actual.float() - expected.float()).abs()
    in_tolerance = error <= atol + rtol * expected.float().abs()
    assert in_tolerance.float().mean().item() >= 0.99
    assert error.max().item() <= maximum


@pytest.mark.parametrize("dtype", TOLERANCES)
@pytest.mark.parametrize("rows,width,live", CASES)
@pytest.mark.parametrize("row_padding", [0, 16])
def test_qsa_sigmoid_mul(rows, width, live, dtype, row_padding):
    torch.manual_seed(42)
    backing = torch.full((rows, width + row_padding), 19.0, dtype=dtype, device="npu")
    output = backing[:, :width]
    gate_backing = torch.empty_like(backing).uniform_(-8, 8)
    gate = gate_backing[:, :width]
    output.uniform_(-2, 2)
    if width and rows:
        gate[:, 0] = -100
        gate[:, -1] = 100
    # Invalid rows must be zero even if unused storage contains NaNs.
    output[live:] = float("nan")
    gate[live:] = float("nan")
    original_gate = gate.clone()
    expected = torch.zeros_like(output)
    expected[:live] = (output[:live].float() * torch.sigmoid(gate[:live].float())).to(dtype)
    pointer = output.data_ptr()

    assert qsa_sigmoid_mul_(output, gate, live) is None
    assert output.data_ptr() == pointer
    assert_gate_close(output, expected)
    assert torch.count_nonzero(output[live:]).item() == 0
    torch.testing.assert_close(gate, original_gate, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(backing[:, width:], torch.full_like(backing[:, width:], 19), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [32, 128])
def test_qsa_sigmoid_mul_graph_replay(rows):
    output = torch.ones((rows, 768), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros_like(output)

    def apply():
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(output, gate, rows)

    # Compile before capture; exercise the same registered op used by QSA.
    apply()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        apply()
    for gate_value in (-4.0, 0.0, 4.0):
        output.fill_(2)
        output[-1].zero_()  # Production attention initializes graph padding.
        gate.fill_(gate_value)
        expected = (output.float() * torch.sigmoid(gate.float())).to(output.dtype)
        graph.replay()
        torch.npu.synchronize()
        assert_gate_close(output, expected)
        assert torch.count_nonzero(output[-1]).item() == 0


def test_qsa_sigmoid_mul_compiled_custom_op():
    def apply(output, gate):
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(output, gate, output.shape[0])
        return output

    compiled = torch.compile(apply, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 32, 128):
        output = torch.full((rows, 768), 2.0, dtype=torch.bfloat16, device="npu")
        gate = torch.full_like(output, 0.5)
        expected = (output.float() * torch.sigmoid(gate.float())).to(output.dtype)
        assert_gate_close(compiled(output, gate), expected)


@pytest.mark.parametrize(
    "shape,gate_shape,live,error",
    [
        ((4, 768), (4, 767), 4, "same shape"),
        ((4, 2, 384), (4, 2, 384), 4, "two-dimensional"),
        ((1, 8193), (1, 8193), 1, "width"),
        ((4, 768), (4, 768), -1, "token count"),
        ((4, 768), (4, 768), 5, "token count"),
    ],
)
def test_qsa_sigmoid_mul_invalid_shape(shape, gate_shape, live, error):
    output = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    gate = torch.empty(gate_shape, dtype=output.dtype, device=output.device)
    with pytest.raises(ValueError, match=error):
        qsa_sigmoid_mul_(output, gate, live)


def test_qsa_sigmoid_mul_invalid_layout_dtype_device():
    output = torch.empty((4, 768), dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError, match="last dimension"):
        qsa_sigmoid_mul_(output[:, ::2], output[:, ::2], 4)
    with pytest.raises(ValueError, match="dtype"):
        qsa_sigmoid_mul_(output, output.float(), 4)
    with pytest.raises(ValueError, match="dtype"):
        qsa_sigmoid_mul_(output.int(), output.int(), 4)
    with pytest.raises(ValueError, match="device"):
        qsa_sigmoid_mul_(output, output.cpu(), 4)
