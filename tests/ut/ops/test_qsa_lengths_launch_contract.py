# SPDX-License-Identifier: Apache-2.0
"""CPU wrapper contracts; device numerical validation is separate."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def wrappers():
    source = (
        Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/prepare_qsa_visible_lengths_triton.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("prepare_qsa_lengths", "prepare_qsa_visible_lengths")
    ]
    lengths_kernel, visible_kernel = MagicMock(), MagicMock()
    namespace = dict(
        torch=torch,
        triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        _prepare_qsa_lengths_kernel=lengths_kernel,
        _prepare_qsa_visible_lengths_kernel=visible_kernel,
    )
    exec(compile(tree, str(source), "exec"), namespace)
    return SimpleNamespace(**namespace), lengths_kernel, visible_kernel


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_visibility_forwards_real_strides_without_mutating_inputs(wrappers, dtype):
    api, _, kernel = wrappers
    positions = torch.arange(12, dtype=dtype)[::2]
    owners = torch.tensor([0, 9, 1, 9, 0, 9], dtype=dtype)[::2]
    lengths = torch.tensor([8, 0, 12, 0], dtype=dtype)[::2]
    output = torch.full((7,), -17, dtype=torch.int32)
    snapshots = [x.clone() for x in (positions, owners, lengths, output)]
    api.prepare_qsa_visible_lengths(positions, lengths, owners, output, 3)
    kernel.__getitem__.assert_called_once_with((3,))
    launch = kernel.__getitem__.return_value.call_args
    assert launch.args[:4] == (positions, lengths, owners, output)
    assert launch.args[4:] == (2, 2, 2, 2)
    assert launch.kwargs == {"num_warps": 1}
    for value, before in zip((positions, owners, lengths, output), snapshots):
        torch.testing.assert_close(value, before, rtol=0, atol=0)


def test_zero_visibility_rows_does_not_launch(wrappers):
    api, _, kernel = wrappers
    empty = torch.empty(0, dtype=torch.int32)
    api.prepare_qsa_visible_lengths(empty, empty, empty, empty, 0)
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("case", ["negative", "positions", "owners", "output"])
def test_visibility_rejects_invalid_capacity_before_launch(wrappers, case):
    api, _, kernel = wrappers
    positions, owners, output = [torch.empty(2, dtype=torch.int32) for _ in range(3)]
    rows = -1 if case == "negative" else 2
    if case == "positions":
        positions = positions[:1]
    elif case == "owners":
        owners = owners[:1]
    elif case == "output":
        output = output[:1]
    with pytest.raises(ValueError):
        api.prepare_qsa_visible_lengths(positions, torch.empty(2), owners, output, rows)
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("requests", [0, 1, 127, 128, 129])
def test_request_boundary_launch_covers_terminal_boundary(wrappers, requests):
    api, kernel, _ = wrappers
    lengths = torch.empty(requests, dtype=torch.int32)
    starts = torch.empty(requests + 1, dtype=torch.int32)
    compressed, residual = torch.empty_like(lengths), torch.empty_like(lengths)
    cu = torch.empty_like(starts)
    api.prepare_qsa_lengths(lengths, starts, compressed, residual, cu, requests, 17)
    kernel.__getitem__.assert_called_once_with(((requests + 128) // 128,))
    launch = kernel.__getitem__.return_value.call_args
    assert launch.args[5:] == (requests, 17)
    assert launch.kwargs == {"COMPRESS_RATIO": 4, "BLOCK": 128, "num_warps": 1}
