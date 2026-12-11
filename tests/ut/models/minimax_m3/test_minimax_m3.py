# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import CompilationConfig, CompilationMode

from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.models.minimax_m3 import (
    MiniMaxM3Attention,
    MiniMaxM3MoE,
    _get_rope_parameters,
    _sparse_attention_layer_ids,
)
from vllm_ascend.models.minimax_m3 import minimax_m3 as m3
from vllm_ascend.models.minimax_m3.minimax_m3 import (
    _MMRS_MAX_TOKENS,
    _MMRS_MIN_TOKENS,
    MiniMaxM3DecoderLayer,
    MiniMaxM3MLP,
    MiniMaxM3Model,
    MiniMaxM3SparseAttention,
    MiniMaxM3SwiGLUOAI,
)


def test_c8_key_scales_follow_physical_page_stride():
    raw = torch.zeros(3, 20)
    cache = raw.as_strided((3, 2, 4, 1), (20, 4, 1, 1), storage_offset=8)
    slots = torch.tensor([0, -1, 5, 11])
    scales = torch.arange(1, 9, dtype=torch.float32)
    key = torch.zeros(4, 2, 2)
    layer = SimpleNamespace(head_dim=2, num_kv_heads=2, int8_v_scale=torch.ones(2, 2))

    def scatter(destination, indices, updates):
        rows = indices.flatten()
        valid = rows >= 0
        destination[rows[valid]] = updates[valid]

    with (
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.torch_npu.npu_dynamic_quant",
            return_value=(key.to(torch.int8), scales),
            create=True,
        ),
        patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", side_effect=scatter, create=True),
    ):
        MiniMaxM3SparseAttention._quantize_kv_int8(layer, key, key, cache, slots)

    expected = torch.zeros_like(raw)
    expected[[0, 0, 1, 1, 2, 2], [8, 12, 9, 13, 11, 15]] = scales[[0, 1, 4, 5, 6, 7]]
    torch.testing.assert_close(raw, expected)


class _FakeQKVProj(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        num_tokens = hidden_states.shape[0]
        qkv = torch.arange(
            num_tokens * 6,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ).reshape(num_tokens, 6)
        return qkv, None


class _IdentityRotary(nn.Module):
    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q, k


class _AssertContiguousAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.saw_contiguous_v = False

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        self.saw_contiguous_v = v.is_contiguous()
        if not self.saw_contiguous_v:
            raise AssertionError(f"Expected contiguous v, got stride {v.stride()}")
        return q + k + v


class _FakeOProj(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return hidden_states, None


def _make_attention() -> MiniMaxM3Attention:
    attention = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
    nn.Module.__init__(attention)
    attention.q_size = 2
    attention.kv_size = 2
    attention.head_dim = 2
    attention.qkv_proj = _FakeQKVProj()
    attention.q_norm = nn.Identity()
    attention.k_norm = nn.Identity()
    attention.rotary_emb = _IdentityRotary()
    attention.attn = _AssertContiguousAttention()
    attention.o_proj = _FakeOProj()
    return attention


class _PairNorm(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return hidden_states
        return hidden_states, residual


class _RecordingAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_shapes: list[torch.Size] = []

    def forward(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del positions
        self.input_shapes.append(hidden_states.shape)
        return hidden_states


def _make_decoder_layer(*, use_sequence_parallel: bool, is_moe: bool = True) -> MiniMaxM3DecoderLayer:
    layer = MiniMaxM3DecoderLayer.__new__(MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = use_sequence_parallel
    layer.is_layer_sparse = is_moe
    layer.input_layernorm = _PairNorm()
    layer.post_attention_layernorm = _PairNorm()
    layer.self_attn = _RecordingAttention()
    if is_moe:
        layer.block_sparse_moe = nn.Identity()
    else:
        layer.mlp = nn.Identity()
    return layer


class TestMiniMaxM3Modeling(unittest.TestCase):
    def test_dspark_last_stage_loads_target_embedding(self):
        pp = SimpleNamespace(world_size=4, is_first_rank=False, is_last_rank=True)
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=PretrainedConfig(
                    vocab_size=4, hidden_size=2, num_hidden_layers=4, rms_norm_eps=1e-6, num_local_experts=0
                )
            ),
            cache_config=None,
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
            quant_config=None,
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
            speculative_config=SimpleNamespace(
                method="dspark",
                uses_target_hidden_states=True,
                draft_model_config=SimpleNamespace(may_use_target_embed=True),
            ),
        )
        module = "vllm_ascend.models.minimax_m3.minimax_m3"
        with (
            patch(f"{module}.get_pp_group", return_value=pp),
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=pp),
            patch(f"{module}.make_layers", return_value=(3, 4, nn.ModuleList())),
            patch(f"{module}.VocabParallelEmbedding", return_value=nn.Embedding(4, 2)),
            patch(f"{module}.GemmaRMSNorm", return_value=nn.Identity()),
            patch.object(MiniMaxM3Model, "get_expert_mapping", return_value=[]),
        ):
            model = MiniMaxM3Model(vllm_config=config)
            weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            assert model.load_weights([("embed_tokens.weight", weight)]) == {"embed_tokens.weight"}
            torch.testing.assert_close(model.embed_tokens.weight, weight)

    def test_mmrs_token_limits(self):
        self.assertEqual(_MMRS_MIN_TOKENS, 256)
        self.assertEqual(_MMRS_MAX_TOKENS, 16384)

    def test_pp_auxiliary_states_match_unsplit_target(self):
        from vllm.v1.worker.gpu.pp_utils import PPHandler

        class TargetLayer(nn.Module):
            use_sequence_parallel = False

            def forward(self, positions, hidden, residual, input_is_sequence_parallel=False):
                return hidden + 1, hidden * 10

        module = "vllm_ascend.models.minimax_m3.minimax_m3"

        def run(cuts):
            incoming = None
            for stage, (start, end) in enumerate(zip(cuts, cuts[1:])):
                group = SimpleNamespace(
                    world_size=len(cuts) - 1, is_first_rank=stage == 0, is_last_rank=stage == len(cuts) - 2
                )
                model = MiniMaxM3Model.__new__(MiniMaxM3Model)
                nn.Module.__init__(model)
                model.start_layer, model.end_layer = start, end
                model.layers = nn.ModuleList([TargetLayer() for _ in range(6)])
                model._enable_eagle3_aux_hidden_states = True
                model.embed_input_ids = lambda ids: torch.ones(2, 3)
                model.norm = lambda hidden, residual: (hidden + residual, None)
                with (
                    patch(f"{module}.get_pp_group", return_value=group),
                    patch(f"{module}.is_forward_context_available", return_value=False),
                    patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
                    patch("vllm.distributed.parallel_state.model_parallel_is_initialized", return_value=True),
                ):
                    model.set_aux_hidden_state_layers((0, 1, 2, 4, 6))
                    handler = SimpleNamespace()
                    PPHandler.configure_aux_hidden_state_relay(handler, SimpleNamespace(model=model))
                    output = model.forward(
                        torch.zeros(2, dtype=torch.long) if group.is_first_rank else None, torch.arange(2), incoming
                    )
                    if not group.is_last_rank:
                        incoming = PPHandler.relay_aux_hidden_states(handler, incoming, output)
                    elif hasattr(PPHandler, "add_upstream_aux_hidden_states"):
                        # vLLM main merges the earlier stages' slots in the runner.
                        return PPHandler.add_upstream_aux_hidden_states(handler, incoming, output)
                    else:
                        # v0.34.0 already collects them through the model's forward.
                        return output

        expected = run((0, 6))
        for cuts in ((0, 2, 4, 6), (0, 0, 3, 6), (0, 3, 6, 6)):
            actual = run(cuts)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(len(actual[1]), 5)

    def test_dspark_receives_residual_added_auxiliary_states(self):
        class _TargetLayer(nn.Module):
            use_sequence_parallel = False

            def forward(self, positions, hidden_states, residual, input_is_sequence_parallel=False):
                return hidden_states + 1, hidden_states * 10

        module = "vllm_ascend.models.minimax_m3.minimax_m3"
        text_config = SimpleNamespace(vocab_size=16, hidden_size=4, num_hidden_layers=6, rms_norm_eps=1e-6)
        for method in (None, "eagle3", "dspark"):
            config = SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=text_config),
                cache_config=None,
                quant_config=None,
                parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
                speculative_config=SimpleNamespace(method=method) if method else None,
                compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            )
            with (
                self.subTest(method=method),
                patch(f"{module}.get_pp_group", return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True)),
                patch(f"{module}.VocabParallelEmbedding", return_value=nn.Embedding(16, 4)),
                patch(f"{module}.make_layers", return_value=(0, 6, nn.ModuleList([_TargetLayer() for _ in range(6)]))),
                patch(f"{module}.GemmaRMSNorm", return_value=_PairNorm()),
                patch(f"{module}.make_pp_empty_intermediate_tensors"),
            ):
                model = MiniMaxM3Model(vllm_config=config)
                model.set_aux_hidden_state_layers((1, 2, 3, 4, 5, 6))
                result = model.forward(None, torch.arange(2), None, inputs_embeds=torch.ones(2, 4))

                if method is None:
                    self.assertIsInstance(result, torch.Tensor)
                else:
                    hidden, auxiliary = result
                    self.assertEqual(len(auxiliary), 6)
                    torch.testing.assert_close(hidden, torch.full((2, 4), 7.0))
                    for index, state in enumerate(auxiliary):
                        torch.testing.assert_close(state, torch.full((2, 4), 12.0 + 11 * index))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_shard")
    def test_decoder_enters_sequence_parallel(
        self,
        shard: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True)
        hidden_states = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        residual = hidden_states + 10
        shard.side_effect = lambda value: torch.nn.functional.pad(value, (0, 0, 0, 1))[:2]

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
        )

        # The O-projection custom op owns the hidden-states ReduceScatter on
        # every path, so the decoder only shards the residual.
        shard.assert_called_once()
        torch.testing.assert_close(shard.call_args.args[0], residual)
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        self.assertEqual(output.shape, torch.Size([3, 2]))
        self.assertEqual(output_residual.shape, torch.Size([2, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_consecutive_moe_keeps_residual_sharded(
        self,
        all_gather: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True)
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        residual = hidden_states + 10
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
            input_is_sequence_parallel=True,
        )

        # Only the normalized attention input is gathered. The residual stays
        # sharded and the O-projection owns the hidden ReduceScatter.
        all_gather.assert_called_once()
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        torch.testing.assert_close(output_residual, residual)
        self.assertEqual(output.shape, torch.Size([3, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_dense_decoder_keeps_sequence_parallel_region(
        self,
        all_gather: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True, is_moe=False)
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        residual = hidden_states + 10
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
            input_is_sequence_parallel=True,
        )

        all_gather.assert_called_once()
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        self.assertEqual(output.shape, torch.Size([3, 2]))
        self.assertEqual(output_residual.shape, torch.Size([2, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_reduce_scatter")
    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_dense_mlp_gathers_and_scatters_sequence_shards(
        self,
        all_gather: Mock,
        reduce_scatter: Mock,
    ) -> None:
        class _Linear(nn.Module):
            def forward(self, value):
                return value + 1, None

        mlp = MiniMaxM3MLP.__new__(MiniMaxM3MLP)
        nn.Module.__init__(mlp)
        mlp.is_sequence_parallel = True
        mlp.gate_up_proj = _Linear()
        mlp.act_fn = nn.Identity()
        mlp.down_proj = _Linear()
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)
        reduce_scatter.side_effect = lambda value: value[:2]

        output = mlp(hidden_states)

        all_gather.assert_called_once_with(hidden_states)
        reduce_scatter.assert_called_once()
        torch.testing.assert_close(output, hidden_states + 2)

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    @patch("vllm_ascend.models.minimax_m3.minimax_m3.get_pp_group")
    def test_pipeline_boundary_restores_full_token_layout(
        self,
        get_pp_group: Mock,
        all_gather: Mock,
    ) -> None:
        class _SequenceParallelLayer(nn.Module):
            use_sequence_parallel = True

            def forward(self, positions, hidden_states, residual, input_is_sequence_parallel=False):
                del positions, input_is_sequence_parallel
                return hidden_states[:2], hidden_states[:2] if residual is None else residual[:2]

        model = MiniMaxM3Model.__new__(MiniMaxM3Model)
        nn.Module.__init__(model)
        model.do_not_compile = True
        model.start_layer = 0
        model.end_layer = 1
        model.layers = nn.ModuleList([_SequenceParallelLayer()])
        model.aux_hidden_state_layers = set()
        model._maybe_add_hidden_state = MethodType(lambda self, states, *_args: states, model)
        get_pp_group.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output = model(
            input_ids=None,
            positions=torch.arange(3),
            intermediate_tensors=None,
            inputs_embeds=torch.arange(6, dtype=torch.float32).reshape(3, 2),
        )

        self.assertEqual(all_gather.call_count, 2)
        self.assertEqual(output["hidden_states"].shape, torch.Size([3, 2]))
        self.assertEqual(output["residual"].shape, torch.Size([3, 2]))

    def test_swiglu_without_fusion_uses_clipped_swiglu(self) -> None:
        activation = MiniMaxM3SwiGLUOAI(
            alpha=1.702,
            beta=1.0,
            limit=7.0,
        )
        gate_up = torch.tensor(
            [[-2.0, 8.0, -9.0, 3.0]],
            dtype=torch.bfloat16,
        )
        activated = torch.randn(1, 2, dtype=torch.bfloat16)

        with patch.object(torch.ops.npu, "npu_clipped_swiglu", return_value=activated, create=True) as clipped_swiglu:
            output = activation(gate_up)

        clipped_swiglu.assert_called_once_with(gate_up, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False)
        self.assertIs(output, activated)

    def test_mxfp8_swiglu_uses_fused_op_and_normalizes_scale(self) -> None:
        activation = MiniMaxM3SwiGLUOAI(
            alpha=1.702,
            beta=1.0,
            limit=7.0,
            use_mx_quant=True,
        )
        gate_up = torch.randn(4, 256, dtype=torch.bfloat16)
        quantized = torch.zeros(4, 128, dtype=torch.float8_e4m3fn)
        raw_scale_2d = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        module = MiniMaxM3SwiGLUOAI.__module__

        with (
            patch(f"{module}.get_dynamic_mx_quant_scale_alg", return_value=0),
            patch(
                f"{module}.torch_npu.npu_swiglu_mx_quant",
                return_value=(quantized, raw_scale_2d),
                create=True,
            ) as fused_op,
            patch.object(
                torch.ops.npu,
                "npu_clipped_swiglu",
                side_effect=AssertionError("unexpected fallback to clipped_swiglu"),
                create=True,
            ),
        ):
            output, actual_scale = activation(gate_up)

        fused_op.assert_called_once_with(
            gate_up,
            activate_left=True,
            swiglu_mode=2,
            clamp_limit=7.0,
            glu_alpha=1.702,
            glu_bias=1.0,
            dst_type=torch.float8_e4m3fn,
            scale_alg=0,
        )
        self.assertIs(output, quantized)
        self.assertEqual(actual_scale.shape, torch.Size([4, 2, 2]))
        torch.testing.assert_close(actual_scale, raw_scale_2d.reshape(4, 2, 2))

        raw_scale_3d = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2)
        gate_up_fp16 = gate_up.to(torch.float16)
        with (
            patch(f"{module}.get_dynamic_mx_quant_scale_alg", return_value=1),
            patch(
                f"{module}.torch_npu.npu_swiglu_mx_quant",
                return_value=(quantized, raw_scale_3d),
                create=True,
            ) as fused_op,
        ):
            _, actual_scale_3d = activation(gate_up_fp16)
        self.assertIs(fused_op.call_args.args[0], gate_up_fp16)
        self.assertEqual(fused_op.call_args.kwargs["scale_alg"], 1)
        self.assertIs(actual_scale_3d, raw_scale_3d)

    def test_mlp_uses_hardware_profile_to_enable_mxfp8_swiglu(self) -> None:
        module = MiniMaxM3MLP.__module__
        scheme_cls = type("AscendW8A8MXFP8DynamicLinearMethod", (), {})
        gate_up_proj = Mock(quant_method=SimpleNamespace(quant_method=scheme_cls()))
        down_proj = Mock(quant_method=SimpleNamespace(quant_method=scheme_cls()))

        config = PretrainedConfig(
            hidden_size=512,
            intermediate_size=1536,
            hidden_act="swigluoai",
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
        )

        for supports_mxfp8 in (True, False):
            profile = Mock()
            profile.supports_weight_format.return_value = supports_mxfp8
            with (
                self.subTest(supports_mxfp8=supports_mxfp8),
                patch(f"{module}.get_current_hardware_profile", return_value=profile),
                patch(f"{module}.MergedColumnParallelLinear", return_value=gate_up_proj),
                patch(f"{module}.RowParallelLinear", return_value=down_proj),
            ):
                activation = MiniMaxM3MLP(config=config).act_fn
                profile.supports_weight_format.assert_called_once_with(WeightFormat.MXFP8)
                self.assertEqual(activation.use_mx_quant, supports_mxfp8)

    def test_moe_passes_swigluoai_config_during_construction(self) -> None:
        config = PretrainedConfig(
            hidden_size=64,
            intermediate_size=32,
            num_local_experts=8,
            num_experts_per_tok=2,
            scoring_func="sigmoid",
            n_shared_experts=1,
            use_routing_bias=False,
            routed_scaling_factor=1.0,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        )
        gate = nn.Identity()
        gate.out_dtype = torch.float32
        experts = nn.Identity()
        experts.moe_config = Mock()
        parallel_config = Mock()
        parallel_config.enable_eplb = False
        parallel_config.eplb_config.num_redundant_experts = 0
        ep_group = Mock()
        ep_group.device_group.size.return_value = 1
        ep_group.rank_in_group = 0

        with (
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.get_ep_group",
                return_value=ep_group,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.MiniMaxM3MLP",
                return_value=nn.Identity(),
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.GateLinear",
                return_value=gate,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.FusedMoEFactory",
                return_value=experts,
            ) as fused_moe,
        ):
            MiniMaxM3MoE(
                config=config,
                parallel_config=parallel_config,
                prefix="model.layers.0.block_sparse_moe",
                is_sequence_parallel=True,
            )

        kwargs = fused_moe.call_args.kwargs
        self.assertTrue(kwargs["is_sequence_parallel"])
        self.assertEqual(kwargs["activation"], "swigluoai_uninterleave")
        self.assertEqual(kwargs["swiglu_alpha"], config.swiglu_alpha)
        self.assertEqual(kwargs["swiglu_beta"], config.swiglu_beta)

    def test_attention_makes_value_states_contiguous(self) -> None:
        attention = _make_attention()
        hidden_states = torch.zeros(3, 4)
        positions = torch.arange(3)

        output = attention(positions=positions, hidden_states=hidden_states)

        self.assertTrue(attention.attn.saw_contiguous_v)
        self.assertEqual(output.shape, (3, 2))

    def test_sparse_attention_layer_ids_ignores_missing_config(self) -> None:
        self.assertEqual(_sparse_attention_layer_ids(PretrainedConfig()), set())

        config = PretrainedConfig(sparse_attention_config={"sparse_attention_freq": [0, 1, 0, 2]})

        self.assertEqual(_sparse_attention_layer_ids(config), {1, 3})

    def test_decoder_uses_transformers_layer_types(self) -> None:
        self._assert_decoder_uses_transformers_layer_types()

    def test_decoder_uses_transformers_layer_types_with_empty_legacy_config(self) -> None:
        self._assert_decoder_uses_transformers_layer_types(sparse_attention_config={})

    def _assert_decoder_uses_transformers_layer_types(self, **config_overrides) -> None:
        config = PretrainedConfig(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=4,
            rotary_dim=4,
            rms_norm_eps=1e-6,
            dense_intermediate_size=32,
            mlp_layer_types=["dense", "sparse"],
            layer_types=["full_attention", "minimax_m3_sparse"],
            index_n_heads=4,
            index_head_dim=8,
            index_topk_blocks=16,
            index_block_size=128,
            index_local_blocks=1,
            **config_overrides,
        )
        module = MiniMaxM3DecoderLayer.__module__
        with (
            patch(f"{module}.MiniMaxM3Attention") as attention,
            patch(f"{module}.MiniMaxM3SparseAttention") as sparse_attention,
            patch(f"{module}.MiniMaxM3MLP") as mlp,
            patch(f"{module}.MiniMaxM3MoE") as moe,
            patch(f"{module}.GemmaRMSNorm", return_value=nn.Identity()),
        ):
            for layer_id in range(2):
                layer = MiniMaxM3DecoderLayer(
                    config=config,
                    prefix=f"model.layers.{layer_id}",
                    model_config=Mock(),
                    cache_config=None,
                    quant_config=None,
                    parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
                )
                self.assertEqual(layer.is_layer_sparse, layer_id == 1)

        attention.assert_called_once()
        sparse_attention.assert_called_once()
        mlp.assert_called_once()
        moe.assert_called_once()
        self.assertEqual(mlp.call_args.kwargs["prefix"], "model.layers.0.mlp")
        self.assertEqual(moe.call_args.kwargs["prefix"], "model.layers.1.block_sparse_moe")
        self.assertTrue(sparse_attention.call_args.kwargs["disable_index_value"])
        self.assertEqual(sparse_attention.call_args.kwargs["sparse_cfg"]["sparse_index_dim"], 8)

    def test_rope_parameters_are_copied_from_config(self) -> None:
        config = PretrainedConfig(
            rope_parameters={
                "rope_theta": 1000000,
                "partial_rotary_factor": 0.5,
            }
        )

        rope_parameters = _get_rope_parameters(config)
        assert rope_parameters is not None
        rope_parameters["partial_rotary_factor"] = 1.0

        self.assertEqual(config.rope_parameters["partial_rotary_factor"], 0.5)


class TestAGMMIntegration(unittest.TestCase):
    def test_m3_agmm_deployment(self):
        config = SimpleNamespace(
            lora_config=None,
            weight_transfer_config=None,
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=True),
        )
        with (
            patch("vllm_ascend.utils.get_ascend_config") as ascend,
            patch.object(m3, "get_offloader", return_value=m3.NoopOffloader()) as offloader,
            patch.object(torch.ops.npu, "npu_add_rms_norm_dynamic_quant", create=True),
        ):
            ascend.return_value.rl_config.enabled = False
            self.assertTrue(m3._supports_m3_agmm(config))
            for obj, attr, value in (
                (config.parallel_config, "use_sequence_parallel_moe", False),
                (ascend.return_value.rl_config, "enabled", True),
                (config, "weight_transfer_config", object()),
                (config, "lora_config", object()),
                (offloader, "return_value", object()),
                (torch.ops.npu, "npu_add_rms_norm_dynamic_quant", None),
            ):
                with self.subTest(attr=attr), patch.object(obj, attr, value):
                    self.assertFalse(m3._supports_m3_agmm(config))

    def test_m3_agmm_normalizes_once(self):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

        for reason in ("threshold", "shard", "residual", "norm", "producer_disabled", "fused"):
            with self.subTest(reason=reason):
                rows = 511 if reason == "threshold" else 512
                x = torch.ones(rows, 8, dtype=torch.bfloat16)
                residual = x.float() if reason == "residual" else x
                norm = Mock(weight=x[0].float() if reason == "norm" else x[0], return_value=(x, x))
                op = Mock()
                op.can_fuse.return_value = reason != "shard"
                activation = QuantizedActivation(
                    data=x.to(torch.int8),
                    scale=torch.ones(rows),
                    orig_dtype=x.dtype,
                    orig_shape=x.shape,
                    quant_key=m3.kInt8DynamicTokenSym,
                )
                with patch.object(m3, "maybe_fused_add_norm_quant", return_value=(activation, x)) as producer:
                    if reason == "producer_disabled":
                        producer.side_effect = lambda x, r, norm, layer: norm(x, r)
                    y, r = m3._run_m3_agmm(op, norm, x, residual, 1023)
                self.assertIs(r, x)
                if reason == "fused":
                    norm.assert_not_called()
                    op.run_fallback.assert_not_called()
                    op.run_quantized.assert_called_once_with(activation.data, activation.scale, 1023)
                    self.assertIs(y, op.run_quantized.return_value)
                else:
                    norm.assert_called_once_with(x, residual)
                    op.run_quantized.assert_not_called()
                    op.run_fallback.assert_called_once_with(x, 1023)
                    self.assertIs(y, op.run_fallback.return_value)

    def test_batch_invariant_uses_shared_norm_fallback(self):
        from vllm_ascend.models.common.ops import fused_norm_quant as fq

        x = torch.ones(512, 8, dtype=torch.bfloat16)
        op = Mock()
        op.layer.custom_op = None
        norm = Mock(weight=x[0], return_value=(x, x))
        fq._fused_add_norm_quant_producers.cache_clear()
        self.addCleanup(fq._fused_add_norm_quant_producers.cache_clear)
        with (
            patch.object(fq, "get_current_hardware_profile"),
            patch.object(fq, "get_ascend_config"),
            patch.object(fq, "get_ascend_input_quant_key", return_value=m3.kInt8DynamicTokenSym),
            patch.object(fq.envs, "VLLM_BATCH_INVARIANT", True),
        ):
            m3._run_m3_agmm(op, norm, x, x, 1023)
        norm.assert_called_once_with(x, x)
        op.run_fallback.assert_called_once_with(x, 1023)
        op.run_quantized.assert_not_called()

    def test_dynamic_graph_reuses_one_projection_node_across_threshold(self):
        graphs = []
        calls = []

        def backend(gm, inputs):
            graphs.append(gm)
            return gm.forward

        class Attention:
            layer_name = "attn"
            qkv_proj = SimpleNamespace(output_size_per_partition=7)

            def __call__(self, positions, hidden_states, precomputed_qkv):
                return precomputed_qkv

        decoder = SimpleNamespace(
            use_sequence_parallel=True,
            is_layer_sparse=False,
            self_attn=Attention(),
            post_attention_layernorm=lambda x, residual: (x, residual),
            mlp=lambda x: x,
        )

        def forward(x, residual, positions):
            return MiniMaxM3DecoderLayer.forward(decoder, positions, x, residual, True)

        def run(x, residual, full_tokens):
            calls.append((x.shape[0], full_tokens))
            return x.new_zeros((full_tokens, 7)), x + residual

        # Use the real schema and fake kernel, with a CPU implementation for this test only.
        lib = torch.library.Library("vllm", "IMPL", "CPU")
        self.addCleanup(lib._destroy)
        with patch.object(m3, "get_forward_context") as context:
            decoder.self_attn.run_rms_norm_quant_agmm = run
            context.return_value.no_compile_layers = {"attn": decoder.self_attn}
            lib.impl("minimax_m3_rms_norm_quant_agmm", m3.minimax_m3_rms_norm_quant_agmm)
            compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
            shapes = ((511, 2043), (512, 2047), (513, 2052), (511, 2042))
            for rows, tokens in shapes:
                x = torch.ones(rows, 16)
                qkv, residual = compiled(x, x.clone(), torch.arange(tokens))
                self.assertEqual(qkv.shape, (tokens, 7))
                torch.testing.assert_close(residual, x + x)
        self.assertEqual(calls, list(shapes))
        self.assertEqual(len(graphs), 1)
        op = torch.ops.vllm.minimax_m3_rms_norm_quant_agmm
        self.assertEqual(sum(node.target in (op, op.default) for node in graphs[0].graph.nodes), 1)

    def test_model_binds_only_local_supported_packed_projections(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(vocab_size=16, hidden_size=4, num_hidden_layers=6)
            ),
            cache_config=None,
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
            quant_config=Mock(),
            speculative_config=None,
        )
        layers = nn.ModuleList([nn.Identity() for _ in range(6)])
        for layer in layers[1:5]:
            layer.self_attn = nn.Module()
            layer.input_layernorm = nn.Identity()
        first, plain, unsupported, packed = layers[1:5]
        plain.self_attn.qkv_proj = nn.Identity()
        for layer in (first, unsupported, packed):
            layer.self_attn.qkv_proj = Mock(spec=m3.AscendMiniMaxM3QKVParallelLinearWithIndexer)

        with (
            patch.object(m3, "get_pp_group", return_value=SimpleNamespace(is_first_rank=False, is_last_rank=False)),
            patch.object(m3, "spec_decode_needs_target_embed", return_value=False),
            patch.object(m3, "make_layers", return_value=(1, 5, layers)),
            patch.object(m3, "make_pp_empty_intermediate_tensors"),
            patch.object(m3, "_supports_m3_agmm", return_value=True) as supported,
            patch.object(m3, "_run_m3_agmm") as run,
            patch.object(m3, "SequenceParallelAllGatherMatmulOp") as make,
        ):
            agmm = Mock(enabled=True)
            make.side_effect = [Mock(enabled=False), agmm]
            MiniMaxM3Model(vllm_config=config)
            supported.assert_called_once_with(config)
            self.assertEqual(
                [c.args[0] for c in make.call_args_list], [unsupported.self_attn.qkv_proj, packed.self_attn.qkv_proj]
            )
            for layer in (first, plain, unsupported):
                self.assertFalse(hasattr(layer.self_attn, "run_rms_norm_quant_agmm"))
            x, residual = torch.ones(2, 16), torch.zeros(2, 16)
            packed.self_attn.run_rms_norm_quant_agmm(x, residual, 7)
            run.assert_called_once_with(agmm, packed.input_layernorm, x, residual, 7)

    def test_decoder_does_not_gather_twice(self):
        decoder = Mock(use_sequence_parallel=True, is_layer_sparse=False)
        decoder.self_attn.run_rms_norm_quant_agmm = Mock()
        x, residual, positions = Mock(shape=(512, 16)), Mock(), Mock(shape=(2047,))
        residual_out, qkv = object(), object()
        decoder.post_attention_layernorm.return_value = (x, residual_out)
        with (
            patch(f"{MiniMaxM3DecoderLayer.__module__}.sp_all_gather") as gather,
            patch.object(torch.ops.vllm, "minimax_m3_rms_norm_quant_agmm") as dispatch,
        ):
            dispatch.return_value = (qkv, residual_out)
            MiniMaxM3DecoderLayer.forward(decoder, positions, x, residual, True)
        gather.assert_not_called()
        decoder.input_layernorm.assert_not_called()
        dispatch.assert_called_once_with(
            x, residual, positions, decoder.self_attn.layer_name, decoder.self_attn.qkv_proj.output_size_per_partition
        )
        decoder.self_attn.assert_called_once_with(positions, x, precomputed_qkv=qkv)
        decoder.post_attention_layernorm.assert_called_once_with(decoder.self_attn.return_value, residual_out)

    def test_small_or_unbound_shard_bypasses_agmm_dispatch(self):
        for rows, bound in ((511, True), (512, False)):
            decoder = Mock(use_sequence_parallel=True, is_layer_sparse=False)
            decoder.self_attn = Mock(spec=["run_rms_norm_quant_agmm"] if bound else [])
            x = torch.ones(rows, 16)
            positions = torch.arange(rows * 4 - 1)
            decoder.input_layernorm.return_value = (x, x)
            decoder.post_attention_layernorm.return_value = (x, x)
            with (
                self.subTest(rows=rows, bound=bound),
                patch.object(m3, "sp_all_gather", return_value=x.repeat(4, 1)) as gather,
                patch.object(torch.ops.vllm, "minimax_m3_rms_norm_quant_agmm") as dispatch,
            ):
                MiniMaxM3DecoderLayer.forward(decoder, positions, x, x, True)
                dispatch.assert_not_called()
                decoder.input_layernorm.assert_called_once_with(x, x)
                gather.assert_called_once_with(x)
                decoder.self_attn.assert_called_once()
                self.assertNotIn("precomputed_qkv", decoder.self_attn.call_args.kwargs)
                self.assertEqual(decoder.self_attn.call_args.kwargs["hidden_states"].shape, (len(positions), 16))

    def test_missing_residual_uses_original_first_layer(self):
        decoder = Mock(use_sequence_parallel=True, is_layer_sparse=False)
        decoder.self_attn.run_rms_norm_quant_agmm = Mock()
        x, positions = Mock(), Mock(shape=(3,))
        decoder.post_attention_layernorm.return_value = (x, x)
        with patch(f"{MiniMaxM3DecoderLayer.__module__}.sp_all_gather", return_value=[1, 2, 3, 4]) as gather:
            MiniMaxM3DecoderLayer.forward(decoder, positions, x, None, True)
        decoder.input_layernorm.assert_called_once_with(x)
        gather.assert_called_once_with(decoder.input_layernorm.return_value)
        decoder.self_attn.assert_called_once_with(positions=positions, hidden_states=[1, 2, 3])

    def test_fake_outputs_describe_trimmed_qkv_and_local_residual(self):
        x, r = Mock(), Mock(shape=(512, 16))
        with patch.object(m3, "get_forward_context") as context:
            outputs = m3._rms_norm_quant_agmm_fake(x, r, Mock(shape=(2047,)), "a", 7)
        context.assert_not_called()
        x.new_empty.assert_called_once_with((2047, 7))
        r.new_empty.assert_called_once_with((512, 16))
        self.assertEqual(outputs, (x.new_empty.return_value, r.new_empty.return_value))

    def test_sparse_attention_consumes_global_qkv_once(self):
        positions, local = torch.arange(7), torch.zeros(2, 16)
        qkv = torch.arange(7 * 12, dtype=torch.float32).reshape(7, 12)
        attn = MiniMaxM3SparseAttention.__new__(MiniMaxM3SparseAttention)
        torch.nn.Module.__init__(attn)
        attn.q_size, attn.kv_size, attn.index_q_size, attn.idx_head_dim = 4, 2, 2, 2
        attn.layer_name, attn.indexer_proj = "attn", None
        attn.qkv_proj = Mock(side_effect=AssertionError("QKV already projected"))
        attn.indexer = SimpleNamespace(index_cache=SimpleNamespace(dtype=torch.bfloat16))
        attn._qk_norm = attn._index_qk_norm = lambda q, k: (q, k)
        attn.rotary_emb = lambda positions, q, k: (q, k)
        attn.o_proj = lambda x: (x, None)
        with (
            patch.object(attn, "_can_fuse_sparse_prepare", return_value=True) as guard,
            patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused,
            patch.object(torch.ops.vllm, "minimax_m3_sparse_forward") as separate,
        ):
            output = attn(positions, local, precomputed_qkv=qkv)
            guard.assert_called_once_with(positions, qkv)
            fused.assert_called_once_with(qkv, positions, output, "attn", None)
            self.assertEqual(output.shape, (7, 4))
            separate.assert_not_called()

            guard.return_value = False
            output = attn(positions, local, precomputed_qkv=qkv)
            separate.assert_called_once()
            torch.testing.assert_close(separate.call_args.args[:5], qkv.split([4, 2, 2, 2, 2], dim=-1))
            self.assertIs(separate.call_args.args[5], output)
            self.assertEqual(output.shape, (7, 4))
            fused.assert_called_once()

            # An unpacked projection still computes the two projections once each.
            attn.qkv_proj = Mock(return_value=(qkv[:, :8], None))
            attn.indexer_proj = Mock(return_value=(qkv[:, 8:], None))
            separate.reset_mock()
            guard.reset_mock()
            hidden = torch.zeros(7, 16)
            attn(positions, hidden)
            guard.assert_called_once_with(positions, hidden)
            attn.qkv_proj.assert_called_once_with(hidden)
            attn.indexer_proj.assert_called_once_with(hidden)
            torch.testing.assert_close(separate.call_args.args[:5], qkv.split([4, 2, 2, 2, 2], dim=-1))


if __name__ == "__main__":
    unittest.main()
