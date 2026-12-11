# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from vllm.config import VllmConfig
from vllm.outputs import RequestError
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.request import Request

from vllm_ascend.core.moe_lora_admission import MoELoRAAdmission

_original_add_request = DPEngineCoreProc.add_request
_original_process_engine_step = DPEngineCoreProc._process_engine_step


def _enabled(config: VllmConfig) -> bool:
    return (
        config.parallel_config.data_parallel_size > 1 and config.lora_config is not None and config.model_config.is_moe
    )


def _admission(core: DPEngineCoreProc) -> MoELoRAAdmission:
    state = getattr(core, "_ascend_moe_lora_admission", None)
    if state is None:
        config = core.vllm_config.lora_config
        assert config is not None
        state = MoELoRAAdmission(core.dp_store, config.max_loras)
        core._ascend_moe_lora_admission = state  # type: ignore[attr-defined]
    return state


def _add_request(self: DPEngineCoreProc, request: Request, request_wave: int = 0) -> None:
    if request.lora_request is None or request.abort_immediately or not _enabled(self.vllm_config):
        _original_add_request(self, request, request_wave)
        return

    admission = _admission(self)
    request_id = request.request_id
    new_reservation = request_id not in admission.requests
    if not admission.reserve(request_id, request.lora_request.lora_int_id):
        error = RequestError(
            code="moe_lora_capacity",
            message=f"The MoE DP group is using its {admission.max_loras} shared LoRA slots. Please retry.",
            retryable=True,
        )
        self._send_finish_outputs_to_client([request_id], request.client_index, FinishReason.ERROR, error)
        if new_reservation and (request.kv_transfer_params or request.ec_transfer_params):
            # Give the connector the same cleanup opportunity as a paused add.
            request.abort_immediately = True
            _original_add_request(self, request, request_wave)
        return

    try:
        _original_add_request(self, request, request_wave)
    except Exception:
        if new_reservation and request_id not in self.scheduler.requests:
            admission.release({request_id})
        raise


def _process_engine_step(self: DPEngineCoreProc) -> bool:
    executed = _original_process_engine_step(self)
    admission = getattr(self, "_ascend_moe_lora_admission", None)
    if admission is None or not admission.requests:
        return executed

    completed = admission.requests.keys() - self.scheduler.requests.keys()
    if completed:
        # An abort can remove a request from the scheduler while a queued GPU
        # batch still references its adapter. Do not release it mid-forward.
        for _, scheduler_output, _ in self.batch_queue or ():
            completed.difference_update(scheduler_output.num_scheduled_tokens)
        if deferred_step := getattr(self, "deferred_step", None):
            completed.difference_update(deferred_step[0].num_scheduled_tokens)
        admission.release(completed)
    return executed


DPEngineCoreProc.add_request = _add_request  # type: ignore[method-assign]
DPEngineCoreProc._process_engine_step = _process_engine_step  # type: ignore[method-assign]
