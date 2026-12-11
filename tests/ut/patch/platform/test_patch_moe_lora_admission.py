# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import patch

from torch.distributed import HashStore
from vllm.lora.request import LoRARequest
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core import DPEngineCoreProc

from vllm_ascend.patch.platform import patch_moe_lora_admission


def _core(store):
    core = object.__new__(DPEngineCoreProc)
    core.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2),
        lora_config=SimpleNamespace(max_loras=1),
        model_config=SimpleNamespace(is_moe=True),
    )
    core.dp_store = store
    core.scheduler = SimpleNamespace(requests={})
    core.output_queue = SimpleQueue()
    core.batch_queue = []
    return core


def _request(request_id, adapter):
    return SimpleNamespace(
        request_id=request_id,
        lora_request=adapter,
        client_index=3,
        abort_immediately=False,
        kv_transfer_params=None,
        ec_transfer_params=None,
    )


def test_group_capacity_rejects_only_the_request_until_gpu_work_has_retired():
    def enqueue(core, request, _request_wave):
        core.scheduler.requests[request.request_id] = request

    store = HashStore()
    dp0, dp1 = _core(store), _core(store)
    a = LoRARequest("A", 1, "/a")
    b = LoRARequest("B", 2, "/b")
    with (
        patch.object(patch_moe_lora_admission, "_original_add_request", side_effect=enqueue),
        patch.object(patch_moe_lora_admission, "_original_process_engine_step", return_value=False),
    ):
        dp0.add_request(_request("a0", a))
        dp1.add_request(_request("a1", a))
        del dp0.scheduler.requests["a0"]
        dp0._process_engine_step()
        dp0.add_request(_request("blocked", b))
        client, outputs = dp0.output_queue.get_nowait()
        (result,) = outputs.outputs
        assert client == 3 and result.request_id == "blocked"
        assert result.finish_reason == FinishReason.ERROR and result.error.retryable
        assert result.error.code == "moe_lora_capacity"
        assert "blocked" not in dp0.scheduler.requests

        del dp1.scheduler.requests["a1"]
        dp1.batch_queue.append((None, SimpleNamespace(num_scheduled_tokens={"a1": 1}), None))
        dp1._process_engine_step()
        dp0.add_request(_request("still-blocked", b))
        assert "still-blocked" not in dp0.scheduler.requests

        dp1.batch_queue.clear()
        dp1._process_engine_step()
        dp0.add_request(_request("retry", b))
        assert dp0.scheduler.requests["retry"].lora_request == b
