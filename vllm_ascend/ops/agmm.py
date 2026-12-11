# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel column projection with INT8 AllGather Matmul."""

import torch
import torch_npu
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym

from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather
from vllm_ascend.ops.linear_op import CustomColumnParallelOp
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


class SequenceParallelAllGatherMatmulOp(CustomColumnParallelOp):
    """Gather token shards and return this rank's output columns, without SP padding.

    Use run() for a BF16 shard. Callers that fuse input quantization with
    another operation can check can_fuse() before producing INT8 data and
    pass it directly to run_quantized().
    """

    # CANN AIV tiling accepts 2, 4 or 8 ranks. The kernel has eight peer address slots.
    SUPPORTED_TP_SIZES = (2, 4, 8)
    MIN_K = 256
    MAX_K = 65535

    def __init__(self, layer):
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

        if layer is None:
            raise ValueError("AGMM requires a column-parallel layer")
        super().__init__(layer)
        self.update_attrs()

        # The activation key alone does not guarantee INT8 projection weights.
        scheme = getattr(self.quant_method, "quant_method", None)
        self.enabled = (
            get_ascend_device_type() == AscendDeviceType.A3
            and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
            and layer.tp_size in self.SUPPORTED_TP_SIZES
            and layer.custom_op is None
            and self.MIN_K <= layer.input_size_per_partition < self.MAX_K
            and self.bias is None
            and not self.gather_output
            and type(scheme) is AscendW8A8DynamicLinearMethod
            and get_ascend_input_quant_key(layer) == kInt8DynamicTokenSym
        )

    def can_fuse(self, x: torch.Tensor) -> bool:
        """Check the local shard before quantization or communication."""
        return (
            self.enabled
            and x.ndim == 2
            and x.shape[0] > 0
            and x.shape[1] == self.layer.input_size_per_partition
            and x.dtype == torch.bfloat16
        )

    def apply_impl(self, input_: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.run(input_), None

    def run(self, x: torch.Tensor, full_num_tokens: int | None = None) -> torch.Tensor:
        """Project an already normalized shard, optionally trimming gathered padding."""
        if x is None:
            raise ValueError("AGMM requires an input shard")
        if not self.can_fuse(x):
            return self.run_fallback(x, full_num_tokens)
        data, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        return self.run_quantized(data, scale, full_num_tokens)

    def run_fallback(self, x: torch.Tensor, full_num_tokens: int | None = None) -> torch.Tensor:
        gathered = sp_all_gather(x)[:full_num_tokens]
        if self.layer.custom_op is self:
            # Calling the linear would re-enter apply() when installed on the layer.
            return self.quant_method.apply(self.layer, gathered, bias=None)
        output = self.layer(gathered)
        return output[0] if self.return_bias else output

    def run_quantized(
        self, data: torch.Tensor, scale: torch.Tensor, full_num_tokens: int | None = None
    ) -> torch.Tensor:
        """Project an eligible INT8 shard with one scale per local row."""
        backend = self.comm_group.device_group._get_backend(torch.device("npu"))
        hcom = backend.get_hccl_comm_name(self.tp_rank)
        output, _ = torch_npu.npu_all_gather_base_mm(
            data,
            self.layer.weight,
            hcom,
            self.tp_size,
            x1_scale=scale.reshape(-1, 1),
            x2_scale=self.layer.weight_scale_fp32.reshape(1, -1),
            gather_output=True,
            output_dtype=torch.bfloat16,
            comm_mode="aiv",
        )
        return output[:full_num_tokens]
