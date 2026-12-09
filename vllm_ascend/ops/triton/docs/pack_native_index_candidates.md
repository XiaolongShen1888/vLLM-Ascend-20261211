# Pack native IndexScore candidates

## Function and interface

`pack_native_index_candidates(columns, scores, logical_ids, context_lens,
query_len, init_blocks, local_blocks)` translates native local TopK columns
into global candidate pairs for the original TP AllGather. It returns int32
`[heads, tokens, topk, 2]`, storing FP32 score bits followed by the logical ID.
Input columns and logical IDs are integer, scores are FP32, contexts are
int32/int64, and all inputs share one device. Strided inputs are supported
directly. Inputs are read-only; the entry allocates its output and launches
one kernel. There is no forwarding wrapper or contiguous-copy path.

For request context `c` and query offset `o`, visible pages are
`max(0, (c + o + 128) // 128)`. Native columns map through the request's logical
ID table. Initial, recent, invisible and invalid pages become `(-inf, -1)`;
[merge_index_candidates](merge_index_candidates.md) restores forced pages once.
Logical IDs must be unique within an owner and disjoint across owners.

## Producer contract

The model uses CANN `MsaIndexScore(return_choice=2)` only when its installed
interface and causal/forced-page conditions supply valid scores. Compact
history excludes the final partial page, so the existing model guard requires
that page to be forced. Forced ranges exceeding TopK are handled by merge's
priority and clipping rules and do not require a different scoring path.
When actual operator capability requires another
scoring backend, that backend uses [pack_scored_index_candidates](pack_scored_index_candidates.md).
Packing and merging do not select a device- or shape-specific framework fallback.

## Validation and compilation

`test_candidate_operators_match_global_torch_and_replay` compares the public
entry and merge with an independent global PyTorch oracle, including strided
inputs and changed graph replay data. `test_index_candidates_real_tp_allgather`
tests actual TP2/TP4 HCCL exchange, equal-score owners and forced-page competition.
The existing installed-CANN test retains the numerical producer check. All
three live in `test_msa_m3_index_postprocess.py` under the Triton E2E directory.

TopK determines a power-of-two tile of at least two lanes so TopK=1 retains
vectorized gather offsets. Empty tables specialize away reads to their null
pointer in the same kernel. Forced counts specialize; token count,
logical width and query length are runtime scalars. Warm up before graph capture.
