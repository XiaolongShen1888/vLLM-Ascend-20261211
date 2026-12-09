# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.model_executor.layers import linear

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

apply_flattened = getattr(linear, "apply_flattened", None)
pytestmark = pytest.mark.skipif(apply_flattened is None, reason="Requires upstream linear input preprocessing")


@pytest.mark.parametrize("rows", [0, 1, 5, 17])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("strided", [False, True])
def test_upstream_linear_dispatch_preserves_prepared_matrix(rows, dtype, strided):
    quantized = torch.empty((rows, 16 if strided else 8), dtype=dtype, device="cpu")
    if strided:
        quantized = quantized[:, ::2]
    scale = torch.ones((rows, 1), device="cpu")
    prepared = PreparedLinearInput(quantized, scale, torch.bfloat16)
    expected = torch.zeros((rows, 4), dtype=torch.bfloat16, device="cpu")
    received = []

    def project(value):
        received.append(value)
        return expected

    actual = apply_flattened(project, prepared)

    assert actual is expected
    assert len(received) == 1 and received[0] is prepared
    assert prepared.quantized is quantized
    assert prepared.scale is scale
