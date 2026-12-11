# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduling, ownership and graph metadata contracts; no NPU execution."""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn_recoverssm_execution as execution
from vllm_ascend.attention import recoverssm_gdn as binding
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMCommitMetadata, AscendGDNRecoverSSMMetadata
from vllm_ascend.compilation import acl_graph
from vllm_ascend.worker.v2 import model_runner as runner_module


def _job(indices=None, *, align=False, context=None):
    return execution.GDNCommitJob(
        context=cast(binding.GDNRecoverSSMCommitContext, context or NS(commit=Mock(), commit_plan=NS(capacity=8))),
        indices=indices if indices is not None else torch.tensor([1, 2, 3], dtype=torch.int32),
        offsets=torch.tensor([0, 4, 8, 12], dtype=torch.int32),
        mapping=None,
        table=torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32) if align else None,
        computed=torch.tensor([7, 15, 23], dtype=torch.int32) if align else None,
        block_size=8 if align else None,
    )


@pytest.mark.parametrize("batch,capacity,expected", [(1, 192, 1), (3, 192, 4), (40, 384, 48), (171, 192, 192)])
def test_bounded_graph_buckets(batch, capacity, expected):
    assert execution.commit_bucket(batch, capacity) == expected
    buckets = execution.commit_buckets(capacity)
    assert buckets[0] == capacity and expected in buckets


def test_capture_warmup_uses_non_default_stream_and_zero_indices(monkeypatch):
    source = _job()
    calls = []
    source.context.commit.side_effect = lambda accepted, indices, *args: calls.append(indices.clone())
    graph = execution.GDNCommitGraph((source,), torch.tensor([2, 1, 3], dtype=torch.int32), 4)
    caller_stream, capture_stream = Mock(), Mock()
    monkeypatch.setattr(torch.npu, "Stream", Mock(return_value=capture_stream))
    monkeypatch.setattr(torch.npu, "stream", contextmanager(lambda *a, **k: (yield)))
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock)

    @contextmanager
    def non_default_capture(*args, stream):
        assert stream is capture_stream and stream is not caller_stream
        capture_stream.wait_stream.assert_called_once_with(caller_stream)
        assert len(calls) == 1
        yield

    monkeypatch.setattr(torch.npu, "graph", non_default_capture)
    graph.capture(caller_stream)
    caller_stream.wait_stream.assert_called_once_with(capture_stream)
    assert len(calls) == 2 and all(not idx.count_nonzero() for idx in calls)


def test_state_commit_step_submits_all_groups_and_close_resets():
    executor = NS(run=Mock(), close=Mock())
    state = execution.AscendGDNRecoverSSMState(cast(execution.GDNCommitGraphRunner, executor))
    metas = []
    for first in (1, 11):
        meta = AscendGDNRecoverSSMMetadata.__new__(AscendGDNRecoverSSMMetadata)
        meta.num_spec_decodes = 2
        meta.recoverssm_context = cast(binding.GDNRecoverSSMCommitContext, object())
        meta.recoverssm_commit = AscendGDNRecoverSSMCommitMetadata(
            torch.tensor([[first], [first + 1]], dtype=torch.int32),
            torch.tensor([0, 4, 8], dtype=torch.int32),
            None, None, None, None,
        )
        metas.append(meta)
    state._step = tuple(metas)
    sampled = torch.tensor([2, 3], dtype=torch.int32)
    state.commit_step(sampled, torch.arange(2), state_indices=None, num_accepted_tokens=torch.ones(2))
    jobs, actual = executor.run.call_args.args
    assert actual is sampled and [j.indices.tolist() for j in jobs] == [[1, 2], [11, 12]]
    assert state._step is None
    state._step = (object(),)
    state.close()
    assert state._step is None and executor.close.call_count == 1


@pytest.mark.parametrize("align", [False, True])
def test_startup_capture_replay_and_eager_fallback(monkeypatch, align):
    stream = object()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.npu, "Stream", Mock(side_effect=AssertionError("unexpected stream")))
    monkeypatch.setattr(execution, "stage_commit_metadata", Mock())
    captures = []

    def fake_capture(graph, capture_stream):
        assert capture_stream is stream
        graph.graph = NS(replay=Mock())
        captures.append(graph)

    monkeypatch.setattr(execution.GDNCommitGraph, "capture", fake_capture)
    runner = execution.GDNCommitGraphRunner(8)
    source = _job(align=align)
    runner.prepare((source,))
    assert len(captures) == len(execution.commit_buckets(8))

    runner.run((source,), torch.ones(3, dtype=torch.int32))
    assert sum(g.graph.replay.call_count for g in captures) == 1
    source.context.commit.assert_not_called()

    # Signature miss (int64) falls back to eager without online capture.
    runner.run((source,), torch.ones(3, dtype=torch.int64))
    assert len(captures) == len(execution.commit_buckets(8))
    source.context.commit.assert_called_once()
    runner.close()
    assert not runner.graphs


@pytest.mark.parametrize("fails", [False, True])
def test_memory_reserve_and_probe_cleanup(monkeypatch, fails):
    runner = runner_module.NPUModelRunner.__new__(runner_module.NPUModelRunner)
    runner.vllm_config = NS(cache_config=NS(block_size=1024, mamba_cache_mode="none"), scheduler_config=NS(max_num_seqs=8))
    runner.cache_config, runner.max_num_reqs, runner.device = runner.vllm_config.cache_config, 8, torch.device("cpu")
    runner.attn_groups, runner.model_state = [], NS(recoverssm=None)
    monkeypatch.setattr(execution, "should_capture_gdn_recovery_graphs", lambda _: True)
    for fn, ret in (("synchronize", None), ("empty_cache", None), ("reset_peak_memory_stats", None),
                    ("memory_allocated", 100), ("max_memory_allocated", 130)):
        monkeypatch.setattr(torch.npu, fn, Mock(return_value=ret))
    monkeypatch.setattr(torch.npu, "mem_get_info", Mock(side_effect=[(500, 1000), (440, 1000)]))
    executor = NS(prepare=Mock(side_effect=RuntimeError("capture failed") if fails else None), close=Mock(), graphs={"k": object()})
    monkeypatch.setattr(execution, "GDNCommitGraphRunner", lambda capacity, **kw: executor)
    monkeypatch.setattr(execution, "_build_profiling_gdn_commit_jobs", lambda _: (_job(),))

    before_params = acl_graph.get_graph_params()
    if fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            execution.profile_gdn_recovery_memory(runner)
    else:
        assert execution.profile_gdn_recovery_memory(runner) == 60 + execution.RECOVERY_GRAPH_SAFETY_MARGIN
        worker = NS(vllm_config=None, model_runner=object())
        monkeypatch.setattr(execution, "profile_gdn_recovery_memory", Mock(return_value=30))
        assert execution.reserve_gdn_recovery_memory(worker, 100) == 70
        with pytest.raises(ValueError, match="leaves no KV cache"):
            execution.reserve_gdn_recovery_memory(worker, 30)
    assert acl_graph.get_graph_params() is before_params
    executor.close.assert_called_once()


def test_capture_policy_guards(monkeypatch):
    from vllm_ascend.attention import gdn_recoverssm_backend as backend
    from vllm_ascend.device.hardware_profile import HardwareCapability

    def make_vc():
        return NS(
            model_config=NS(enforce_eager=False),
            cache_config=NS(use_replayssm=True),
            speculative_config=NS(num_speculative_tokens=3),
            compilation_config=NS(cudagraph_mode=execution.CUDAGraphMode.FULL),
            parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
        )

    supported = {HardwareCapability.TILELANG_GDN_RECOVERSSM}
    monkeypatch.setattr(backend, "get_current_hardware_profile", lambda: NS(supports=lambda cap: cap in supported))
    assert execution.should_capture_gdn_recovery_graphs(make_vc())
    for mutate in (
        lambda vc: setattr(vc.model_config, "enforce_eager", True),
        lambda vc: setattr(vc.compilation_config, "cudagraph_mode", execution.CUDAGraphMode.NONE),
        lambda vc: setattr(vc, "speculative_config", None),
        lambda vc: setattr(vc.cache_config, "use_replayssm", False),
        lambda vc: setattr(vc.parallel_config, "pipeline_parallel_size", 2),
        lambda vc: setattr(vc.parallel_config, "decode_context_parallel_size", 2),
    ):
        vc = make_vc()
        mutate(vc)
        assert not execution.should_capture_gdn_recovery_graphs(vc)
    supported.clear()
    assert not execution.should_capture_gdn_recovery_graphs(make_vc())


def test_extra_graph_hooks_isolate_qwen4_from_other_model_states(monkeypatch):
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
    from vllm_ascend.worker.v2.model_states import (
        capture_model_state_extra_graphs,
        close_model_state_extra_graphs,
        reserve_model_state_extra_graph_memory,
    )
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    monkeypatch.setattr(execution, "reserve_gdn_recovery_memory", Mock(return_value=1234))
    monkeypatch.setattr(execution, "capture_gdn_recovery_graphs", Mock(return_value=7))
    qwen4_state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
    runner = NS(close=Mock())
    qwen4_state.recoverssm = execution.AscendGDNRecoverSSMState(cast(execution.GDNCommitGraphRunner, runner))
    assert qwen4_state.reserve_extra_graph_memory(object(), 4096) == 1234
    assert qwen4_state.capture_extra_graphs(object()) == 7
    qwen4_state.close_extra_graphs()
    runner.close.assert_called_once()

    hybrid = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    hybrid.recoverssm = RecoverSSMState()
    for other_runner in (NS(model_state=hybrid), NS(), NS(model_state=None)):
        assert reserve_model_state_extra_graph_memory(NS(model_runner=other_runner), 4096) == 4096
        assert capture_model_state_extra_graphs(other_runner) == 0
        assert close_model_state_extra_graphs(other_runner) is None


@pytest.mark.parametrize("graph_enabled", [False, True])
def test_align_bookkeeping_runs_after_commit_with_worker_kernels(monkeypatch, graph_enabled):
    events = []
    source = _job(align=True)
    source.context.commit.side_effect = lambda *a, **kw: events.append("commit")
    postprocess = Mock(side_effect=lambda *a, **kw: events.append("align"))
    monkeypatch.setattr(execution, "postprocess_align", postprocess)
    coordinator = execution.GDNCommitGraphRunner(8)
    if graph_enabled:
        graph = NS(update=lambda *a: None, replay=lambda: events.append("commit"))
        coordinator.graphs[coordinator._graph_key((source,), torch.ones(3, dtype=torch.int32))] = cast(
            execution.GDNCommitGraph, graph
        )
    state = execution.AscendGDNRecoverSSMState(coordinator)
    meta = AscendGDNRecoverSSMMetadata.__new__(AscendGDNRecoverSSMMetadata)
    meta.num_spec_decodes = 3
    meta.recoverssm_context = source.context
    meta.recoverssm_commit = AscendGDNRecoverSSMCommitMetadata(
        source.indices.view(-1, 1), source.offsets, source.mapping, source.table, source.computed, source.block_size
    )
    state._step = (meta,)
    accepted = torch.tensor([1, 2, 3], dtype=torch.int32)
    state.commit_step(accepted, torch.arange(3), state_indices=torch.zeros(3, dtype=torch.int32), num_accepted_tokens=torch.ones(3, dtype=torch.int32))
    assert events == ["commit", "align"]
    assert postprocess.call_args.kwargs == {"count": 3, "block_size": 8, "width": 2, "kernels": state.metadata_kernels}


def test_profiling_jobs_and_warmup_registration_forward_cache_layout(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv_shape = (1536, 6) if is_conv_state_dim_first() else (6, 1536)
    kv_spec = NS(shapes=(conv_shape, (8, 128, 128), (8, 4, 257)), dtypes=(torch.bfloat16, torch.bfloat16, torch.float32), block_size=1024)
    conv = torch.zeros((4, *conv_shape), dtype=torch.bfloat16)
    checkpoint = torch.zeros((4, 8, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((4, 8, 4, 257), dtype=torch.float32)
    ops_calls, meta_calls = [], []
    layer = NS(
        use_gdn_recoverssm=True, num_k_heads=2, tp_size=1, kv_cache=(conv, checkpoint, replay),
        A_log=torch.zeros(8, dtype=torch.float32), dt_bias=torch.zeros(8, dtype=torch.bfloat16),
        _gdn_recoverssm_ops=NS(register_warmup=lambda **kw: ops_calls.append(kw)),
    )
    vllm_config = NS(
        compilation_config=NS(static_forward_context={"gdn.0": layer, "ple.0": NS(use_gdn_recoverssm=False)}),
        scheduler_config=NS(max_num_seqs=16),
        cache_config=NS(mamba_cache_mode="align"),
        speculative_config=NS(num_speculative_tokens=3),
    )
    monkeypatch.setattr(execution, "get_mamba_cache_mode", lambda _: "align")
    monkeypatch.setattr(execution, "get_kv_cache_config_builder", lambda _: object())
    monkeypatch.setattr(
        execution,
        "get_kv_cache_groups_from_builder",
        lambda *_: [
            NS(layer_names=["gdn.0"], kv_cache_specs={"gdn.0": kv_spec}, block_size=1024),
            NS(layer_names=["ple.0"], kv_cache_specs={"ple.0": kv_spec}, block_size=1024),
        ],
    )
    runner = NS(vllm_config=vllm_config, cache_config=vllm_config.cache_config, model_config=NS(max_model_len=143360),
                max_num_reqs=8, device=torch.device("cpu"), get_kv_cache_layer_configs=lambda: {})
    jobs = execution._build_profiling_gdn_commit_jobs(runner)
    assert len(jobs) == 1 and jobs[0].table is not None and jobs[0].table.shape == (8, 140)

    meta_kernels = NS(register_warmup=lambda **kw: meta_calls.append(kw))
    recoverssm = execution.AscendGDNRecoverSSMState(
        execution.GDNCommitGraphRunner(16, metadata_kernels=meta_kernels), metadata_kernels=meta_kernels
    )
    model_state = NS(recoverssm=recoverssm, _mamba_state_idx_gpu=torch.zeros(16, dtype=torch.int32), num_accepted_tokens_gpu=torch.ones(16, dtype=torch.int32))
    execution.register_gdn_recoverssm_warmup(
        vllm_config,
        NS(kv_cache_groups=[NS(layer_names=["gdn.0"], kv_cache_spec=NS(block_size=1024))]),
        NS(block_tables=[NS(gpu=torch.zeros((16, 12), dtype=torch.int32))]),
        model_state=model_state,
    )
    assert len(ops_calls) == 1 and ops_calls[0]["checkpoint_stride"] == tuple(checkpoint.stride())
    assert ops_calls[0]["block_table_widths"] == (12,) and ops_calls[0]["block_sizes"] == (1024,)
    assert len(meta_calls) == 1 and meta_calls[0]["table_strides"] == [(12, 1)]
