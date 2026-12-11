# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU wrapper, cache-key and no-allocation warmup tests for recovery metadata."""

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang.gdn_recoverssm import metadata


@pytest.mark.parametrize("mapped,align,copy_accepted", [(False, False, True), (True, True, False)])
def test_stage_key_excludes_live_batch_bucket_and_addresses(mapped, align, copy_accepted):
    kernels = metadata.GDNRecoverSSMMetadataKernels()
    launch = Mock()
    kernels.stage_kernel = launch
    capacity, width = 8, 7
    for batch, bucket in ((1, 2), (3, 4), (4, 8)):
        accepted = torch.arange(2 * batch + 2, dtype=torch.int32)[1::2]
        indices = torch.arange(2 * batch, dtype=torch.int32)[::2]
        offsets = torch.arange(2 * (batch + 1), dtype=torch.int32)[::2]
        metadata.stage_commit_metadata(
            accepted,
            indices,
            offsets,
            torch.arange(2 * batch, dtype=torch.int32)[::2] if mapped else None,
            torch.zeros((capacity + 4, width * 2), dtype=torch.int32)[:, ::2] if align else None,
            torch.arange(2 * (capacity + 4), dtype=torch.int32)[::2] if align else None,
            torch.empty(capacity, dtype=torch.int32),
            torch.empty(bucket, dtype=torch.int32),
            torch.empty(bucket + 1, dtype=torch.int32),
            torch.empty(bucket, dtype=torch.int32),
            torch.empty((capacity, width), dtype=torch.int32) if align else None,
            torch.empty(capacity, dtype=torch.int32) if align else None,
            copy_accepted=copy_accepted,
            kernels=kernels,
        )
        _, tensors, live_batch, sampled_rows, live_bucket = launch.call_args.args
        assert tensors[1].data_ptr() == indices.data_ptr()
        assert (live_batch, sampled_rows, live_bucket) == (batch, accepted.numel(), bucket)
    assert launch.call_count == 3
    assert len({call.args[0] for call in launch.call_args_list}) == 1


def test_align_warmup_and_live_count_invariance(monkeypatch):
    kernels = metadata.GDNRecoverSSMMetadataKernels()
    compile_mock = Mock()
    monkeypatch.setattr(kernels.align_kernel, "compile", compile_mock)
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("warmup allocation")))
    metadata.warmup_align_metadata(
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int64),
        torch.ones(8, dtype=torch.int32),
        block_size=1024,
        width=7,
        kernels=kernels,
    )
    assert [c.args[0].mapped for c in compile_mock.call_args_list] == [False, True]

    launch = Mock()
    kernels.align_kernel = launch
    for batch in (1, 3):
        metadata.postprocess_align(
            torch.arange(batch),
            torch.ones(batch, dtype=torch.int32),
            torch.arange(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            torch.zeros(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            count=batch,
            block_size=1024,
            width=7,
            kernels=kernels,
        )
        assert launch.call_args.args[-1] == batch
    assert launch.call_args_list[0].args[0] == launch.call_args_list[1].args[0]


def test_invalid_staging_shapes_fail_before_compilation():
    kernels = metadata.GDNRecoverSSMMetadataKernels()
    kernels.stage_kernel = Mock(side_effect=AssertionError("invalid launch"))
    with pytest.raises(ValueError):
        metadata.stage_commit_metadata(
            torch.ones(3, dtype=torch.int32),
            torch.ones(5, dtype=torch.int32),
            torch.arange(6, dtype=torch.int32),
            None, None, None,
            torch.empty(8, dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
            torch.empty(5, dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
            None, None,
            kernels=kernels,
        )
