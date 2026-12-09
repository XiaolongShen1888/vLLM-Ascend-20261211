# Pack scored Index K candidates

## Function and interface

`pack_scored_index_candidates(scores, table, visible_tokens, world, rank,
topk, init_blocks, local_blocks)` returns int32 `[heads, tokens, topk, 2]`
FP32-score-bit/global-ID pairs from an unfused scorer. Scores are FP32
`[heads, tokens, width]`; the table and visible-token vector have one row per
query token. Tables and lengths are integer and all inputs share one device.
Inputs are read-only and may be strided. The public entry normalizes strided
inputs to dense lane storage for the Ascend paired-sort compiler; already
contiguous scorer outputs incur no copy. It owns validation, allocation,
tiling and grid selection. Ranking always uses the same Triton kernel.

## Algorithm

Local column `j` maps to global page `j * world + rank`. Negative table entries
and pages outside the query's visible history are invalid. Initial pages get
score `1e30`; recent pages get `1e29`, overriding initial scores on overlap,
as in the main score path. Exact FP32 score-descending/ID-ascending paired
sorting chooses local TopK. Invalid output pairs contain `(-inf, -1)`.

One Triton kernel scans history in bounded tiles, retaining at least TopK
between tiles. Its working set is independent of history width. This replaces
the former PyTorch `_rank_index_candidates` composition and its materialized
sort/gather/stack intermediates. There is no framework fallback. Finite logical
IDs must be below `2**24`, the exact FP32 integer sort-key range.

The candidate AllGather and final [merge](merge_index_candidates.md) retain
their existing responsibilities. On this path forcing is already encoded in
scores, so the caller passes zero forced counts to merge.

## Validation and compilation

`test_candidate_operators_match_global_torch_and_replay` in the Triton E2E
`test_msa_m3_index_postprocess.py` checks global TopK, ties, missing pages,
short/empty history, long multi-tile histories, strided inputs and graph replay.
The same public entry participates in the TP2/TP4 real-AllGather test.

TopK and the power-of-two tile specialize. The tile is at most 1024 unless the
output TopK itself requires more storage. History width, token count, rank and
world are runtime scalars without value specialization. Shape/stride alignment
and dtype may still create normal Triton variants.
