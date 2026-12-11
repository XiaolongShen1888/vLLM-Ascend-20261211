# SPDX-License-Identifier: Apache-2.0
"""Current QSA transaction tests (historical dualstream test-file name).

PR24537 replaced the old explicit stream fork with widened projection/shared
quantization. Verify its real current interfaces instead of removed helpers.
Device kernels are boundary mocks; these are not NPU numerical tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


def make_indexer(*, skip_topk=False, pcp=False):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    raw = SimpleNamespace(num_actual_tokens=2, pcp_context=object() if pcp else None)
    layer._metadata = Mock(return_value=(raw, raw))
    layer.skip_topk = skip_topk
    layer.index_n_heads, layer.index_kv_heads, layer.index_head_dim = 4, 1, 128
    layer._update_and_compress = Mock()
    layer._select = Mock(side_effect=lambda query, metadata, out, **kw: out)
    return layer, raw


@pytest.mark.parametrize("skip_topk", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_precomputed_projection_preserves_cache_update_and_mtp_reuse(skip_topk, pcp):
    layer, raw = make_indexer(skip_topk=skip_topk, pcp=pcp)
    layer.project_qk = Mock(side_effect=AssertionError("projection was duplicated"))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    query, key = torch.zeros(4, 4, 128), torch.ones(4, 1, 128)
    out = torch.full((2, 3), 7, dtype=torch.int32)
    payload = torch.empty(4, 67, dtype=torch.int32) if pcp else None
    actual, _ = layer(
        hidden,
        positions,
        out,
        attn=None,
        projected_index_query=query,
        projected_index_key=key,
        indexer_pcp_payload=payload,
    )
    assert actual is out
    layer.project_qk.assert_not_called()
    args = layer._update_and_compress.call_args.args
    rows = 4 if pcp else 2
    torch.testing.assert_close(args[0], key[:rows])
    torch.testing.assert_close(args[1], positions[:rows])
    assert args[2] is raw and args[3] is raw
    assert layer._update_and_compress.call_args.kwargs["pcp_payload"] is payload
    assert layer._select.call_count == int(not skip_topk)
    if not skip_topk:
        torch.testing.assert_close(layer._select.call_args.args[0], query[:2])


@pytest.mark.parametrize("missing", ["query", "key", "both"])
def test_incomplete_precomputed_pair_uses_single_normal_projection(missing):
    layer, _ = make_indexer()
    q, k = torch.zeros(2, 4, 128), torch.zeros(2, 1, 128)
    layer.project_qk = Mock(return_value=(q, k))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    out = torch.zeros(2, 3, dtype=torch.int32)
    layer(
        hidden,
        positions,
        out,
        attn=None,
        projected_index_query=None if missing in ("query", "both") else q,
        projected_index_key=None if missing in ("key", "both") else k,
    )
    layer.project_qk.assert_called_once()
    torch.testing.assert_close(layer.project_qk.call_args.args[0], hidden[:2])
    layer._update_and_compress.assert_called_once()


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_shared_transaction_projects_once_and_preserves_mtp_capture_fallback(
    monkeypatch, fused, separate, mtp, capture
):
    hidden, positions = torch.zeros(2, 8), torch.arange(2)
    output, gate = torch.zeros(2, 2, 4), torch.ones(2, 2, 4)
    prepared = object()
    projection = torch.zeros(2, 24, dtype=torch.bfloat16)
    index_projection = torch.zeros(2, 8)
    layer = SimpleNamespace(
        fuse_indexer_projection=fused,
        use_fused_qsa_prepare=True,
        layer_name="mtp.layers.0" if mtp else "layers.0",
        qkv_proj=Mock(return_value=(projection, None)),
        indexer=SimpleNamespace(index_qk_proj=Mock(return_value=(index_projection, None))),
        _run_qsa=Mock(),
        _main_fused_norm_rope_eligible=Mock(return_value=True),
    )
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer}),
    )
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(qsa, "prepare_qsa_dynamic_quant", prepare)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda *_: True)
    monkeypatch.setattr(qsa, "can_fuse_qsa_separate_projection_prepare", lambda *_: separate)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capture)
    qsa._qsa_shared_dynamic_quant_with_output(hidden, positions, output, gate, layer.layer_name)
    layer._run_qsa.assert_called_once()
    kwargs = layer._run_qsa.call_args.kwargs
    assert kwargs["gate"] is gate
    if fused:
        prepare.assert_not_called()
        layer.qkv_proj.assert_called_once_with(hidden)
        assert kwargs["fused_projection"] is projection
        layer.indexer.index_qk_proj.assert_not_called()
    else:
        prepare.assert_called_once_with(layer.qkv_proj, hidden)
        layer.qkv_proj.assert_called_once_with(prepared)
        if separate and not (mtp and capture):
            layer.indexer.index_qk_proj.assert_called_once_with(prepared)
            assert kwargs["index_projection"] is index_projection
            assert kwargs["fused_projection"] is projection
        else:
            layer.indexer.index_qk_proj.assert_not_called()
            assert kwargs["qkv"] is projection
            assert kwargs["prepared_input"] is prepared


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("strided", [False, True])
def test_constructed_merged_projection_fallback_matches_separate_weights(monkeypatch, dtype, strided):
    # Construct through the production owner: the independent indexer projection
    # is deleted here, so an upstream-forward fallback cannot pass this test.
    class Projection(torch.nn.Linear):
        def __init__(self, width):
            super().__init__(8, width, bias=False, dtype=dtype)
            self.output_size = width

        def forward(self, x):
            return super().forward(x), None

    main = Projection(12)
    index = Projection(6)
    with torch.no_grad():
        main.weight.copy_(torch.arange(96).reshape(12, 8).to(dtype) / 128)
        index.weight.copy_(torch.arange(48).reshape(6, 8).to(dtype) / 128)

    def init_attention(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.qkv_proj = main
        self.indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
        torch.nn.Module.__init__(self.indexer)
        self.indexer.index_qk_proj = index
        self.indexer.index_n_heads, self.indexer.index_kv_heads, self.indexer.index_head_dim = 2, 1, 2
        self.indexer.indexer_dtype = dtype
        self.indexer.q_layernorm = object()
        self.indexer.rotary_emb = object()
        self.indexer._fused_norm_rope_eligible = lambda *_: False
        self.indexer.configure_cache_format = Mock()
        self.q_size, self.kv_size, self.num_heads, self.num_kv_heads, self.head_dim = 4, 2, 2, 1, 2
        self.attn_output_gate = True
        self.layer_name = "model.layers.0.self_attn"
        self.o_proj = lambda x: (x, None)

    def merged_projection(qkv, width):
        merged = Projection(12 + width)
        with torch.no_grad():
            merged.weight.copy_(torch.cat((qkv.weight, index.weight)))
        return merged

    def project_main(self, projection, positions):
        q_gate, key, value = projection.split((8, 2, 2), -1)
        query, gate = q_gate.view(-1, 2, 4).chunk(2, -1)
        return query.flatten(1), key, value, gate.flatten(1)

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "_project_qkv_gate", project_main)
    monkeypatch.setattr(qsa, "AscendQwen4ExpQSAQKVIndexerLinear", merged_projection)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda _: None)
    monkeypatch.setattr(qsa, "can_fuse_qsa_qkv_indexer_projection", lambda *_: True)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_dtype_skip_layers=[]),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        lora_config=None,
    )
    layer = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix="model.layers.0.self_attn")
    assert layer.fuse_indexer_projection
    assert not hasattr(layer.indexer, "index_qk_proj")
    layer._main_fused_norm_rope_eligible = lambda *_: False
    # Emulate an unsupported input after the permanent weight transformation.
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: False)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda _: False)
    monkeypatch.setattr(qsa.current_platform, "opaque_attention_op", lambda: False)
    monkeypatch.setattr(qsa, "_encode_layer_name", lambda name: name)
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    monkeypatch.setattr(
        qsa, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer})
    )
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rmsnorm", lambda norm, x: x * 0.5)
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rope", lambda rotary, positions, x: x + 0.25)
    data = torch.arange(32, dtype=dtype).reshape(4, 8) / 32
    hidden = data[::2] if strided else data[:2].clone()
    positions = torch.arange(2)
    reference_main = torch.nn.functional.linear(hidden, main.weight)
    ref_q, ref_k, ref_v, ref_gate = project_main(layer, reference_main, positions)
    reference_index = torch.nn.functional.linear(hidden, index.weight)
    expected_iq = reference_index[:, :4].reshape(2, 2, 2) * 0.5 + 0.25
    expected_ik = reference_index[:, 4:].reshape(2, 1, 2)

    side = SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=torch.zeros(2, dtype=torch.int32),
        logical_positions=positions,
        seq_lens=torch.tensor([2]),
    )
    main_meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.arange(2))
    layer.indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    layer.indexer.token_topk, layer.indexer.compress_ratio = 3, 1
    layer.indexer.skip_topk = False
    layer.topk_indices_buffer = torch.zeros(2, 3, dtype=torch.int32)
    layer.kv_cache = (torch.zeros(1, 128, 1, 2, dtype=dtype), torch.zeros(1, 128, 1, 2, dtype=dtype))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={layer.layer_name: layer}, attn_metadata={layer.layer_name: main_meta, "raw": side}
        ),
    )

    def index_forward(hidden, positions, out, **kwargs):
        torch.testing.assert_close(kwargs["projected_index_query"], expected_iq)
        torch.testing.assert_close(kwargs["projected_index_key"], expected_ik)
        return out, None

    def store(cache, slots, rows):
        cache[0, slots] = rows

    def attend(owner, query, cache, meta, output, **kwargs):
        torch.testing.assert_close(query.flatten(1), ref_q)
        torch.testing.assert_close(cache[0][0, :2].flatten(1), ref_k)
        torch.testing.assert_close(cache[1][0, :2].flatten(1), ref_v)
        output.copy_((query.flatten(1) + ref_k.repeat(1, 2) + ref_v.repeat(1, 2)).view_as(output))

    layer.indexer.forward = index_forward
    layer.impl = qsa.AscendQSAImpl(2, 2, 1, 1, "auto")
    layer.impl.forward = attend
    monkeypatch.setattr(qsa, "qsa_store_cache_rows_fused", store)
    expected = (ref_q + ref_k.repeat(1, 2) + ref_v.repeat(1, 2)) * torch.sigmoid(ref_gate)
    torch.testing.assert_close(layer(positions, hidden), expected, rtol=0, atol=0)
