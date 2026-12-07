# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.core.sched.scheduler import Scheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput


class DeepseekV41CacheOnlyScheduler(Scheduler):
    """Complete dedicated producer requests after the last prefill chunk."""

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if any(model_runner_output.sampled_token_ids):
            raise RuntimeError("A DeepSeek V4.1 cache-only producer returned sampled tokens.")

        # The Core consumes runner output after the KV-ready event. Reuse its
        # prompt-completion path and keep the flag scoped to this scheduler step.
        was_encoder_only = self.is_mm_encoder_only
        self.is_mm_encoder_only = True
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self.is_mm_encoder_only = was_encoder_only
