# Build Index Decode metadata

## Function

`build_index_decode_metadata` prepares complete owner-local history pages,
logical IDs and context lengths while remapping the entire batch's Index K
slots in one launch. MiniMax-M3.1-Flash imports this public entry directly.

## Interface and algorithm

Inputs are a local page table `[R, W]`, sequence lengths `[R]`, all batch slots,
uniform Decode query length, shard count/rank and pages per interleave stripe.
The table contains 128-token physical page IDs. For a native scheduling block
spanning `128 * TP * n` tokens, the metadata builder expands block `b` to
`b*n+j` before this operator; `n=1` uses the table directly.

Column `c` represents logical page
`((c // stripe) * shards + rank) * stripe + c % stripe`. Complete nonnegative
pages before `(seq_len - 1) // 128` are compacted in logical order. Physical
padding is zero, logical padding is `-1`, and valid lengths are in tokens.
Context lengths are `seq_len - query_len`.

The caller supplies contiguous output buffers `(pages, logical, lengths,
context_lens, local_slots)`. The operator writes and returns the same buffers,
preserving graph replay addresses. Tables and input sequence lengths may be
strided. All tensors reside on the same device; page/length tensors are integer.
The independent slot grid includes Prefill suffixes and graph padding even
when they exceed the number of active Decode rows. Each slot has the mapping
described in [remap_index_slots](remap_index_slots.md).

## Validation and compilation

`test_fused_index_decode_metadata_matches_torch_on_replay` in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
compares exact integer outputs with a PyTorch global-page oracle and replays
changed inputs. It covers TP2/TP4 owners, n=1/n>1, boundaries, strided tables,
mixed-batch slots and padding. CPU builder tests separately cover pure Prefill
and zero-active-Decode dispatch to the standalone slot entry.

The page scan is tiled to at most 256 columns per iteration. Rank, active row
count, width and slot count are runtime scalars without value specialization;
shards, stripe and tile sizes specialize. Warm up reachable variants before
capturing the graph. This is the extracted fused metadata path, not a new
scheduler, allocation policy or scoring backend.
