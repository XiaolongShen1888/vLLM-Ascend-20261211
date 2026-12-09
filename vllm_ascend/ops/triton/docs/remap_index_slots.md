# Remap Index K slots

## Function and interface

`remap_index_slots(source, output, shards, rank)` writes and returns the
caller-owned output vector. Both vectors are contiguous int32/int64 tensors on
the same device. The output address is preserved for graph replay.

For a nonnegative source slot `s`, page `p = s // 128` belongs to rank
`p % shards`. Its owner writes `(p // shards) * 128 + s % 128`; every other rank
and every negative input slot writes `-1`. A scheduling block's local pages
remain consecutive for n>1. Empty vectors perform no launch.

The Python entry validates the vectors/rank and computes tiling and grid.
There is one launchable Triton kernel, with no extra forwarding kernel.
MiniMax-M3.1-Flash uses this entry for pure Prefill and zero-active-Decode
batches; mixed batches use [build_index_decode_metadata](build_index_decode_metadata.md).

## Validation and compilation

`test_indexer_dcp_group_slots_on_graph_replay` in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
checks exact slot values, actual cache writes, differing group IDs/spans,
padding and replay addresses with an independent PyTorch oracle.

Slots are processed in 256-element tiles. Shard count specializes; rank and
slot count do not. No scoring, communication or model configuration is changed.
