# Remap Index K slots

## Function and interface

`remap_index_slots(source, output, shards, rank)` writes and returns the
caller-owned output vector. The metadata builder supplies equal-length,
disjoint contiguous int32/int64 vectors on one device, a positive shard count
and `0 <= rank < shards`. Source is read-only; output is written in place and
its address is preserved for graph replay.

For a nonnegative source slot `s`, page `p = s // 128` belongs to rank
`p % shards`. Its owner writes `(p // shards) * 128 + s % 128`; every other rank
and every negative input slot writes `-1`. A scheduling block's local pages
remain consecutive for n>1. Empty vectors perform no launch.

The builder guarantees this input contract; the Python entry computes tiling and grid.
There is one launchable Triton kernel, with no extra forwarding kernel.
MiniMax-M3.1-Flash uses this entry for Decode, Prefill and mixed batches,
including zero-active-Decode rows and graph padding. History lengths use
the shared `build_local_key_lengths` entry; Index K reads its group's native
block table, with the existing page expansion when a manager block holds
more than one local kernel page.

## Validation and compilation

`test_indexer_dcp_group_slots_on_graph_replay` in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
checks exact slot values, actual cache writes, differing group IDs/spans,
padding and replay addresses with an independent PyTorch oracle.

Slots retain 256-element tiles to bound each vector program's live state.
Shard count specializes; rank and
slot count do not. No scoring, communication or model configuration is changed.
