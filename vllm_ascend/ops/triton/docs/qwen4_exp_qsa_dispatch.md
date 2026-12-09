# Qwen4Exp QSA dispatch support kernels

## Description

| Request | Attention path |
| --- | --- |
| Prefill with a request plan | Union GBSA |
| Decode | Standard GBSA, including decode-only graph replay |

- **Packing**: the indexer selects 2048 tokens in groups of four. A compact row therefore contains 512 complete-group IDs followed by three residual-token slots. `pack_qsa_group_indices_npu` writes the complete groups and reconstructs up to three visible residual tokens. `-1` denotes an invalid lane.
- **Standard GBSA preparation**: `prepare_qsa_gbsa_inputs` compacts valid complete-group IDs, replicates them per KV head, and gathers the request block-table row. By default, padded group tiles of at least 32 lanes sort the valid prefix in ascending order; smaller tiles and `sort_complete_groups=False` preserve selection order. Sparse indices and counts describe complete groups only. GBSA uses `residual_block_mode=1` to include the residual tail implicitly.
- **Strided sorting input**: when sorting is enabled and compact-index columns are non-contiguous, `_copy_qsa_compact_rows_kernel` first copies the logical rows into a temporary contiguous device buffer. This avoids incorrect sort lowering for strided loads. Contiguous inputs and sorting-disabled calls retain the original single preparation launch. Inputs, dtype and device are unchanged; no persistent workspace or PyTorch computation fallback is introduced.
- **MTP selection reuse**: when `skip_topk=True`, the compact buffer supplies the complete-group IDs and residual-token positions saved at draft step 0. Standard GBSA preparation derives the effective visible length from these saved tail slots. The caller reuses the same compact buffer while query positions and sequence lengths advance.
- **Shared Union preparation**: `AscendQSAMetadataBuilder.prepare_step_metadata()` computes per-query visible lengths and prepares request boundaries, row maps and block tables once per step for layers that share the same metadata. The worker invokes it after all cache metadata has been built.
- **Multi-request batching**: Union Prefill requests with contiguous query rows can share one GBSA call. Each request forms its own groups of up to eight query rows. Unused lanes in the row map are set to `-1`.
- **Per-layer Union preparation**: the AscendC operator `QsaUnionInputs` uses the layer's compact indices, shared visible lengths and row map to produce Union indices, block counts and the exact mask for GBSA.

## Tensor ABI

| Tensor | Direction | Shape | Dtype/layout |
| --- | --- | --- | --- |
| compact group indices | input | `[query_rows, groups + 3]` | int32/int64, strided 2-D; values fit INT32 |
| query positions | input | `[query_rows]` | int32/int64; values fit INT32 |
| sequence lengths | input | `[requests]` | int32/int64; packing honors the element stride |
| token-to-request map | input | `[query_rows]` | int32/int64 |
| block table | input | `[requests, pages]` | int32, arbitrary positive row/column stride |
| GBSA sparse indices | output | `[kv_heads, query_rows, groups]` | int32, valid prefix defined by sparse counts |
| GBSA sparse counts | output | `[kv_heads, query_rows]` | int32, complete-group counts only |
| effective visible lengths | output | `[query_rows]` | int32, passed to GBSA as `seqused_kv` |
| cumulative query lengths | output | `[query_rows + 1]` | int64, one query per GBSA row |
| per-query block table | output | `[query_rows, pages]` | same dtype as the input block table, contiguous |

The Qwen3.8 LightningIndexer ABI fixes `token_topk=2048`, `compress_ratio=4`, and therefore `groups=512`.
Group IDs, tail positions, query positions and sequence lengths must fit INT32 even when their input tensors use INT64. Request IDs must address an existing request; negative indexing follows Torch semantics.

The first `groups` entries in each compact row are group IDs; the final three entries are token positions, with `-1` marking unused tail slots. Let `current_visible = min(max(position + 1, 0), request_length)`. Tail slots are valid when their token positions are nonnegative and below `request_length`. If any are valid, preparation sets the effective visible length to `max(valid_tail_token + 1)`; otherwise it uses `floor(current_visible / 4) * 4`. Complete-group IDs must be nonnegative and less than `floor(effective_visible / 4)` to count as valid.

Only the first `sparse_count[head, row]` output indices may be consumed. The sorting path fills the remaining entries with `-1`; the selection-order path leaves the invalid suffix unspecified. Full-group IDs can be noncontiguous. The effective visible length defines the boundary used for group validity and implicit residual selection; sparse counts give the number of selected complete groups.

## Tiling, specialization, and graph constraints

Cache-store helpers (`qsa_store_cache_rows`, key/position and packed stores, combined K/V stores, and fused K/V packing) require their flattened slot map to have element stride one. A non-unit flat view such as `slots[::2]` raises `ValueError` before any store; it is not silently copied. Negative and out-of-capacity slot values retain their masked, no-write behavior.

- `GROUPS`, `GROUP_BLOCK`, `KV_HEADS`, `TABLE_BLOCK`, `SORT_COMPLETE_GROUPS`, `REQUEST_LAYOUT`, and QSA packing widths are `tl.constexpr`. Their variant sets depend on model dimensions, layout/mode flags and bounded powers of two. The explicit output width equals `GROUPS`.
- Residual-token positions and effective visible lengths are runtime data.
- KV length, visible length, row count, tensor strides, and request IDs are runtime values. Backend type/alignment specialization still applies; packing sequence-length stride 1 versus a strided view can select distinct bounded variants.
- `TABLE_BLOCK` is the bounded power-of-two capacity of the configured block table.
- The optional strided-input copy specializes on its logical `WIDTH=groups+3`, power-of-two `BLOCK`, and integer dtype. It is not launched for the normal column-contiguous decode layout. Tensor contents do not select a different launch path.
- Triton-Ascend 3.6.0.post2 only requires power-of-two `tl.arange` ranges in SIMT mode. The A3 HACC lowering used here accepts and emits the fixed 515-lane QSA packing range; a real-NPU compile/run test and TTIR are retained with validation evidence.

PCP full-graph execution uses standard GBSA with its padded metadata.

## Validation

### Production reachability and evidence scope

Standalone main plus PR #24538 reaches standard GBSA preparation, pack-only selection, raw cache stores and the existing row-program compression entry. It does not contain the optional model callers supplied by PR #24537. This is a standalone/composed-tree distinction, not evidence that all added interfaces are unused across the five-PR series.

The following audit uses PR #24537 at `a6a301453`, #24538 at `81eb53fb4`, #24539 at `906c4c6dd`, #24540 at `6d5512e42`, #24541 at `34b77e024`, and main at `482b1bf2e`:

| Interface or path | Provider | Production consumer and conditions |
| --- | --- | --- |
| Dynamic-quant packet and prefix | #24538 `qsa_projection_quant.py` | #24537 `qsa.py`: shared-quant transaction and Indexer prefix reuse, subject to projection/dtype/layout and hotpath guards |
| `prepare_qsa_lengths` | #24538 lengths module | #24537 `prepare_step_metadata`: prepares persistent compressed/residual lengths and query boundaries; falls back to existing Torch preparation when absent |
| Joint raw or packed key/position store | #24538 `qsa.py` | #24537 Indexer cache update, through `_fused` aliases; requires the hotpath and a position cache |
| Pack plus main K/V store | #24538 packing wrapper | #24537 `lightning_indexer.py`: passes K/V, caches, slots and optional source-row map when main-store inputs and hotpath are available |
| Mapped row-program compression | #24538 existing compression entry extension | #24537 Indexer fallback passes `source_row_map` for packed PCP rows |
| Segmented fused compression | #24539 `qsa_compressed_cache.py` | #24537 `try_qsa_compress_groups_norm_rope_store`, for eligible ratio-four inputs; this launches the segments kernel, not #24538's tiled kernel |
| `qsa_compress_norm_mrope_store` tiled entry | #24538 | No production caller found in main or these five PR heads; retained as an explicitly tested alternative, with no model-performance attribution |
| Standalone `qsa_store_kv_rows` | #24538 | No production caller found; distinct from the combined packing transaction above |

PR #24537's `use_qsa_hotpath` requires A3/A5 and the projection, compressed-cache and RMSNorm/MRoPE modules supplied by #24538 and #24539. Merely applying #24537 plus #24538 therefore does not enable every path. PRs #24540/#24541 own GDN/model integration and MoE/HC work; neither supplies a direct caller for the two unconsumed interfaces above. Independent Git bases do not imply independent optimized runtime paths.

Operator tests establish local contracts only. Static cross-PR caller evidence does not establish that a particular model configuration takes the branch, model latency/throughput, dataset accuracy, or whole-model startup/serving specialization counts. Those claims require an explicitly composed tree and matched model runs; successful graph replay alone is insufficient. The tiled alternative must not replace the established segments path without same-input correctness and performance evidence, including packed PCP layouts and graph replay.

### Bounded A3 sort comparison

An A3 operator-subchain experiment used BF16 Q/K/V, 4 query heads, 2 KV heads, head dimension 128, a 131072-token context and 512 shuffled selected groups. It included preparation, metadata, downstream GBSA and output copy, with identical inputs for sorting on/off. Both modes passed an independent dense FP32 reference in all three cases (100% mixed-tolerance pass rate; BF16 `atol=rtol=2^-6`, maximum absolute error below 0.001).

| Decode rows | Sorting off | Sorting on | On/off latency change |
| --- | --- | --- | --- |
| 1 | 93.303 us | 97.224 us | +4.20% |
| 4 | 147.219 us | 122.799 us | -16.59% |
| 16 | 228.189 us | 182.414 us | -20.06% |

These are NPUGraph-replay device-event medians: 10 calls per graph, 10 replays per sample, 12 alternating A/B rounds after warmup; per-case sample CV was below 0.7%. The single-row regression is retained rather than presented as a universal improvement. Eager dispatch measurements were approximately 0.45 ms in both modes and noisier; they do not establish a comparable improvement. Neither measurement is full-layer or model latency.

Using a new private Triton cache and instrumenting the compiler entry, default sorted preparation for contiguous INT32 indices, 512 groups, 2 KV heads and table width 1024 produced two startup compilations across row counts 1/4/16. Twenty subsequent passes over those three shapes with changed index contents produced zero additional compilations. This bounded operator workload does not establish whole-model serving coverage or the variant count for other dtypes, layouts or model configurations.

The experiment reused A3 native binaries with CANN 9.3.0.P253, Triton Ascend 3.6.0.post2, Torch 2.13.0 and torch-npu 2.13.0.post1. Matched model performance/dataset accuracy and new A5 evidence remain outstanding.

Run CPU semantic coverage with:

```bash
pytest -q tests/ut/models/qwen4_exp/test_attention_dispatch.py tests/ut/models/qwen4_exp/test_gbsa_preparation.py
```

Run the native kernel and integration tests on A3 or A5 with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py
```

The file includes independent PyTorch expectations for packing and GBSA preparation, covering residual boundaries, invalid holes, ragged requests, and a non-contiguous block table. Sorting regressions cover shuffled selections at widths 31/128/511/512, both ordering modes, strided columns, and exact INT32/INT64 group IDs above `2^24`; these tests apply to A3 and A5. Packing-width and ragged-table tests marked `Requires Ascend A3` skip on A5. Integer indices, counts, and effective visible lengths require exact equality. Local A3 evidence does not establish A5 execution coverage.

Run the saved-tail MTP regression separately with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qsa_gbsa_preparation_reuses_saved_mtp_tail
```

The test checks that complete-group indices, sparse counts, and effective visible lengths follow the saved compact selection during MTP reuse.

The production QSA-to-CANN GBSA integration path is covered by:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qwen4_exp_gbsa_matches_dense_reference \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qwen4_exp_gbsa_npugraph_replays_updated_input
```

These tests pass compact LI-v2 indices through
`qsa_gbsa_attention`, compare the BF16 output with an independent dense FP32
attention reference, and cover eager execution, `torch.compile`, and NPUGraph
replay after updating an input. Triton packing and metadata outputs remain
exactly compared in `test_qwen4_exp_qsa.py`, as required for integer and index
results.

## Origin and differences

These kernels are Ascend-specific adapters for the upstream Qwen4Exp QSA metadata contract. They preserve the selected group set and residual-token semantics; the default sorter changes group order for locality, while the explicit sorting-disabled path preserves selection order.
