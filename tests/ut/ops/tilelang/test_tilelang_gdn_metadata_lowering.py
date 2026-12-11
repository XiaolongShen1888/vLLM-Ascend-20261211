# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile frontend coverage without device allocation or kernel execution."""

import pytest

from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import PlanKey, StateCommitKey, plan_kernel, state_commit_kernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactKey, compact_kernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.metadata import align_kernel, stage_kernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import (
    FusedVerifyKey,
    SimtVerifyKey,
    fused_verify_kernel,
    simt_verify_kernel,
)


@pytest.mark.parametrize(
    "mapped,align,copy_accepted,dtype",
    [(False, False, True, "int32"), (True, True, False, "int64")],
)
def test_native_stage_lowering_preserves_dynamic_counts(mapped, align, copy_accepted, dtype):
    tilelang = pytest.importorskip("tilelang")
    strides = ((2,), (2,), (2,), (2,), (14, 2), (2,), (1,), (1,), (1,), (1,), (7, 1), (1,))
    kernel = stage_kernel((dtype,) * 12, strides, 8, 7, mapped, align, copy_accepted)
    assert "__simt_vf__" in tilelang.lower(kernel, target="ascend").kernel_source
    assert [str(p.name) for p in kernel.params][-3:] == ["batch", "sampled_rows", "bucket"]


def test_native_align_lowering_with_mixed_integer_types():
    tilelang = pytest.importorskip("tilelang")
    kernel = align_kernel(
        ("int64", "int32", "int32", "int32", "int32", "int32"), ((1,), (2,), (2,), (2,), (1,), (1,)), 1024, 7, True
    )
    assert "__simt_vf__" in tilelang.lower(kernel, target="ascend").kernel_source
    assert str(kernel.params[-1].name) == "count"


def test_native_verify_and_commit_lowering_preserve_dynamic_scalars():
    tilelang = pytest.importorskip("tilelang")
    ss, rs = (8 * 16384, 16384, 128, 1), (8 * 4 * 257, 4 * 257, 257, 1)
    fused = fused_verify_kernel(
        FusedVerifyKey(
            "float32", "bfloat16", "int32", "int32",
            (1,), (8, 1), (8, 1), (1,), (1536, 128, 1), (1536, 128, 1), (1536, 128, 1),
            ss, rs, (1,), (1,), (1024, 128, 1),
            2, 8, 4, 24, True, 128**-0.5, 1.0, 20.0,
        )
    )
    simt = simt_verify_kernel(
        SimtVerifyKey(
            ("float32", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16", "bfloat16",
             "float32", "float32", "int32", "int32", "bfloat16"),
            ((1,), (8, 1), (8, 1), (1,), (256, 128, 1), (256, 128, 1), (1024, 128, 1),
             ss, rs, (1,), (1,), (1024, 128, 1)),
            2, 8, 4, 8, 48, True, 128**-0.5, 1.0, 20.0,
        )
    )
    plan = plan_kernel(PlanKey(("int32",) * 6, ((1,),) * 6, 32, 1, 4, 1, False, False, 1))
    compact = compact_kernel(CompactKey(2, 8, 4, 512, 3, 32, (1,), "int32", "bfloat16", False, 48, 1))
    state = state_commit_kernel(
        StateCommitKey(2, 8, 4, 32, (1,), "int32", "bfloat16", (16384, 128, 1), (4 * 257, 257, 1), False, 48, 128, 4)
    )
    for kernel, tail in (
        (fused, ["rows", "pages"]),
        (simt, ["rows", "pages"]),
        (plan, ["batch"]),
        (compact, ["batch", "pages"]),
        (state, ["batch", "pages"]),
    ):
        assert [str(p.name) for p in kernel.params][-len(tail) :] == tail
        assert tilelang.lower(kernel, target="ascend").kernel_source
