# MiniMax-M3 decode index ordering

`decode_index_postprocess_sorted` in `msa/msa_m3_index_topk.py` filters and
orders logical page IDs and writes INT32 valid counts in one Triton launch.
Both `minimax_m3_index_decode(sort_indices=True)` and CANN Indexer CP after
the shared candidate merge call this wrapper. Scoring dispatch is unchanged.

## Interface

| Parameter | Contract |
| --- | --- |
| `raw` | Read-only INT32/INT64 `[H,B*Q,K]` candidate IDs; strided inputs accepted |
| `seq_lens` | Read-only INT32/INT64 `[B]` lengths including Q query tokens |
| `indices`, `counts` | Disjoint caller-owned INT32 outputs `[H,B*Q,K]` and `[H,B*Q]`; contiguous for Indexer CP |
| `decode_query_len` | Positive uniform query width Q |
| `init_blocks`, `local_blocks` | Nonnegative forced-page counts, default zero |

All tensors share one NPU. Producers guarantee shape, dtype and ID bounds;
valid IDs must be below `FP32_INDEX_SENTINEL` (`2**24`) for exact FP32 sorting.
Indexer CP supplies contiguous outputs; legacy caller layouts are unchanged.
Only outputs are written. Contiguous input copies remain private; empty-token
inputs launch nothing. Existing output storage is preserved for graph replay.

## Selection and launch

For query offset `o`, visible pages are
`V = ceil(max(seq_lens[b] - Q + o + 1, 0) / 128)`.
Keep IDs in `[0,V)` within the first `min(K,V)` slots, sort ascending and pad
with `-1`; counts equal the number of valid IDs. Initial/recent pages are
inserted before ordinary winners, without duplicating their overlap. Ordinary
input candidates must exclude these forced pages.

The 128-token page matches the cache/scoring layout. Existing TopK16 tiling
processes four rows per program; other widths use one. The wrapper selects
grid and tiling for both runtime and capture. Page size, TopK, row/tile sizes,
sentinel and forced-page counts are constexpr; sizes/strides remain runtime
arguments, subject to Triton's ordinary dtype/alignment specialization.

## Validation

The existing A5 suite `test_msa_m3_index_topk.py` covers strided inputs/outputs,
counts, guard regions, empty/padded rows and replay. Indexer CP integration
and forced pages are checked by `test_native_sharded_tp_graph_replay` in
`test_msa_m3_index_postprocess.py`, using real CANN/HCCL on TP2/TP4 and an
independent CPU candidate/dense-history oracle. Tests use M3.1-Flash TopK16;
generic helper cases do not imply support for additional model configurations.
