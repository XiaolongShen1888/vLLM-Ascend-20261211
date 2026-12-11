# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JitWarmupRegistry integration tests for GDN RecoverSSM TileLang kernels."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_worker, make_registry
from vllm_ascend.ops.tilelang import gdn_recoverssm as pkg
from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops
from vllm_ascend.ops.tilelang.gdn_recoverssm.metadata import GDNRecoverSSMMetadataKernels

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")

_WARMUP_KW = dict(
    a_log_dtype=torch.float32,
    dt_bias_dtype=torch.bfloat16,
    checkpoint_stride=(8 * 16384, 16384, 128, 1),
    replay_stride=(8 * 4 * 257, 4 * 257, 257, 1),
    conv_dtype=torch.bfloat16,
    conv_channels=2048,
    conv_history_len=3,
    conv_shared_dim_stride=1,
    num_layers=4,
    capacity=16,
    align=False,
)


def _stage(meta: GDNRecoverSSMMetadataKernels, batch: int, bucket: int, dtype: torch.dtype = torch.int32) -> None:
    meta.stage_commit_metadata(
        torch.ones(batch, dtype=dtype),
        torch.ones(batch, dtype=dtype),
        torch.arange(batch + 1, dtype=dtype),
        None,
        None,
        None,
        torch.empty(16, dtype=dtype),
        torch.empty(bucket, dtype=dtype),
        torch.empty(bucket + 1, dtype=dtype),
        torch.empty(bucket, dtype=dtype),
        None,
        None,
        copy_accepted=True,
    )


def _make_fake_jit_impl(counter: list[int]):
    jit_impl = MagicMock()
    jit_impl._kernel_cache = {}

    def parse_args(*args, **kwargs):
        del kwargs
        return tuple((getattr(a, "dtype", type(a).__name__), a.stride() if hasattr(a, "stride") else None) for a in args), {}

    def compile_fn(*args, **kwargs):
        counter[0] += 1
        return MagicMock()

    def launch(*args, **kwargs):
        key, _ = parse_args(*args, **kwargs)
        if key not in jit_impl._kernel_cache:
            jit_impl._kernel_cache[key] = compile_fn(*args, **kwargs)
        return jit_impl._kernel_cache[key](*args)

    jit_impl.func.parse_args.side_effect = parse_args
    jit_impl.compile.side_effect = compile_fn
    jit_impl.side_effect = launch
    return jit_impl


@pytest.fixture
def npu_warmup_env(monkeypatch):
    counter = [0]
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)

    from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import GenericCommitJitKernel, PlanJitKernel, StateCommitJitKernel
    from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel
    from vllm_ascend.ops.tilelang.gdn_recoverssm.metadata import AlignMetadataJitKernel, StageMetadataJitKernel
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import FusedVerifyJitKernel, SimtVerifyJitKernel

    for cls in (
        FusedVerifyJitKernel,
        SimtVerifyJitKernel,
        PlanJitKernel,
        CompactJitKernel,
        StateCommitJitKernel,
        GenericCommitJitKernel,
        StageMetadataJitKernel,
        AlignMetadataJitKernel,
    ):
        monkeypatch.setattr(cls, "_build_jit", lambda self, _key: _make_fake_jit_impl(counter))

    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        yield npu, counter


def test_import_and_registration_do_not_import_tilelang(monkeypatch):
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    with patch.dict(sys.modules, {"tilelang": None}):
        kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 8, "bfloat16"))
        meta = GDNRecoverSSMMetadataKernels()
        with make_registry().activate():
            kernels.register_warmup(**_WARMUP_KW)
            meta.register_warmup(capacity=16, align=False)
        assert sys.modules["tilelang"] is None


def test_warmup_serving_zero_compiles_and_capture_guard(npu_warmup_env):
    npu, counter = npu_warmup_env
    kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 8, "bfloat16", max_cube_blocks=24, max_vector_blocks=48))
    meta = GDNRecoverSSMMetadataKernels()
    worker = make_mock_worker()
    with worker.model_runner.jit_warmup_registry.activate():
        kernels.register_warmup(**_WARMUP_KW)
        meta.register_warmup(capacity=16, align=False)

    with (
        patch.object(kw, "HAS_TRITON", False),
        patch.object(kw, "HAS_TILELANG", True),
        patch.object(kw, "_register_dcp_warmup"),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)

    # 2 FusedVerify + 2 Plan + 1 Compact + 1 StateCommit + 4 StageMetadata = 10
    assert counter[0] == 10
    for batch, bucket in ((1, 2), (3, 4), (5, 8)):
        _stage(meta, batch, bucket)
    assert counter[0] == 10

    npu.is_current_stream_capturing.return_value = True
    _stage(meta, 2, 4)
    with pytest.raises(RuntimeError, match="not warmed before ACL Graph capture"):
        _stage(meta, 2, 4, dtype=torch.int64)
    assert counter[0] == 10


def test_warmup_deduplicates_profiling_cache_and_checks_device(npu_warmup_env):
    npu, counter = npu_warmup_env
    meta = GDNRecoverSSMMetadataKernels()
    _stage(meta, 2, 4)
    assert counter[0] == 1

    registry = make_registry()
    with registry.activate():
        meta.register_warmup(capacity=16, align=False)
    registry.warmup()
    assert counter[0] == 4

    npu.current_device.return_value = 1
    with pytest.raises(RuntimeError, match="each NPU worker device"):
        _stage(meta, 2, 4)
