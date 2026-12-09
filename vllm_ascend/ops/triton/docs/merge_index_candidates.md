# Merge Index K candidates

## Function and interface

`merge_index_candidates(packed, context_lens, query_len, world, rank,
init_blocks, local_blocks)` returns int32 ID-sorted TopK and valid counts.
`packed` is `[world * heads, tokens, topk, 2]` int32 FP32-score-bit/ID pairs in
rank-major AllGather order. Contexts are integer; all inputs share a device and
may be strided. Inputs are read-only. The public entry validates inputs,
allocates output and computes tiling/grid internally.

The rank's head interval is `[rank * heads // world, (rank + 1) * heads // world)`.
If it is empty because heads are fewer than ranks, the corresponding head is
replicated. Empty head/token dimensions return shaped empty outputs. The
operator has no four-head, TP2/TP4 or K=16 specialization guard; model-level
parallel configuration constraints remain the model's responsibility.

## Algorithm and semantics

One Triton kernel loads every owner's candidates for a destination head,
orders by exact FP32 score descending then logical page ID ascending, restores
disjoint initial/recent forced ranges, and sorts selected IDs ascending.
It emits trailing `-1` and valid counts. Owner-local IDs are unique and disjoint
across owners; native packing excludes forced pages before this merge. For the
scored path, forcing is already in scores and merge receives zero forced counts.
If forced ranges exceed TopK, initial-only pages retain their higher priority;
recent pages override initial scores on overlapping pages, as in main.

The merge uses one generalized Triton implementation with no PyTorch fallback
or device-type branch. Logical IDs must be below `2**24` for exact FP32 keys.
The original candidate AllGather is unchanged.

## Validation and compilation

`test_candidate_operators_match_global_torch_and_replay` compares exact IDs and
counts with a global PyTorch oracle for four heads, TP2/TP4, TopK=16, strided
inputs, boundary lengths, forcing and changed replay inputs. The real HCCL
`test_index_candidates_real_tp_allgather` checks TP2/TP4 ties across owners,
a forced current page competing for the last TopK slot and unique output IDs.
These are in the existing Triton `test_msa_m3_index_postprocess.py` E2E file.

The sort tile is `max(32, next_power_of_2(world * topk))`, retaining the CANN
sort's minimum vector width for small candidate sets. TopK, tile size and forced
counts specialize. Token/head counts, first head and query length are runtime
scalars. Warm up reachable variants before capture; outputs stay at their
captured addresses during replay. Hardware and timing results are recorded
against the actual tested commit, never inferred from importability.
