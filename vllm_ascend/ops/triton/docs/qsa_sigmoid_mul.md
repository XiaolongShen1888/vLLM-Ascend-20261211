# qsa_sigmoid_mul_

## Description

- **Function**: Apply the Qwen4Exp QSA attention output gate in place and clear
  rows outside a caller-specified live prefix. This is a model-layer operator.
- **Formula**, for row `r` and column `c`:

  ```text
  output[r, c] = output[r, c] * sigmoid(gate[r, c])  if r < num_actual_tokens
                 0                                otherwise
  ```

- **Algorithm flow**: Launch one program per element or row tile. Load the output and
  gate for live rows, promote to FP32, evaluate sigmoid and multiplication, and
  store in the output dtype. Mask columns outside the row width. Invalid rows
  are written as zero without reading their input values.
- **Supported modes**: FP16, BF16 and FP32 NPU tensors, eager execution and NPU
  graph capture/replay. The production QSA optimization bundle is enabled on
  Ascend A3/A5 only when all companion modules are available. Other devices or
  unsupported model configurations retain the existing QSA model path.
- **Production caller**: `AscendQwen4ExpQSAAttention.forward` in
  `vllm_ascend/models/qwen4_exp/qsa.py`, between attention and `o_proj`. It calls
  `torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_`. The caller passes the
  **physical row count**, because attention already zeros graph-padding output
  and projection writes the gate for every physical row. Reading live attention
  metadata during Dynamo profiling can incorrectly specialize this count to zero.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `output` | Input/Output | Attention result, overwritten by its gated value | FP16/BF16/FP32 Tensor | `[rows, width]`, ND, inner stride 1 |
| `gate` | Input | Gate logits; unchanged | Same dtype/device/shape as `output` | ND, inner stride 1 |
| `num_actual_tokens` | Attribute | Length of the live row prefix; production uses `rows` | Python int | Scalar |

There is no return value, allocation or synchronization in the wrapper. The
custom-op schema declares `output` mutable; its fake implementation returns
`None` without running device code.

## Constraints

- Both matrices reside on the same NPU and have identical supported dtype and
  shape. Their storage must not overlap; rows within either tensor must not
  overlap. The production caller allocates separate dense output and gate buffers.
- The last stride is one. Independent positive outer strides may include row
  padding. Unsupported devices, dtypes, shapes and inner strides are rejected.
- `width <= 8192` bounds the row kernel's local storage. The target model's
  widest supported configuration, TP1, uses width 6144.
- `0 <= num_actual_tokens <= rows`. Empty rows or an empty width are a no-op.
- Live inputs are finite. No input-value assumption is made for invalid rows;
  even NaNs in those rows must produce exact zero output. Gate is never modified.
- Shape, layout and the Python row count are fixed during an individual graph
  capture. Input contents can change between replays. This interface does not
  read a device-side dynamic token count.
- Below 128 physical rows, use one row per program and
  `BLOCK_SIZE = next_power_of_2(width)` to retain decode parallelism. At 128 or
  more rows, dense inputs use flat 8192-element blocks, avoiding row-padding
  computation. Strided inputs group up to eight rows per program, with a budget
  of 8192 tile elements to bound local storage. The fixed eight-warp launch
  policy avoids autotuning during capture. The benchmark below measures this
  policy directly.
- This operator does not replace an upstream Triton kernel. Override-table
  registration and upstream signature/count tests are **N/A**.

## Origin and Differences

- **Origin**: A new fused implementation of the existing QSA expression
  `output * torch.sigmoid(gate)`, not a new model computation or new weights.
- **Differences**: Fuse sigmoid, multiplication and optional invalid-row clearing
  into one launch; use FP32 intermediate arithmetic; write into the existing
  attention output buffer instead of creating a separate gated result.
- **Companion PR boundary**: Runtime/metadata integration and this gate belong to
  #24887. Projection and sparse helpers belong to #24538; compressed cache, GBSA
  and rotary paths belong to #24539. GDN/PCP and MoE/HC remain in #24540 and
  #24541. The runtime capability check preserves the established model path
  while the optional QSA bundle is absent. No companion implementation is copied
  into this operator.

## Test Cases

The reference evaluates `output.float() * sigmoid(gate.float())` for live rows,
casts to the output dtype, and sets remaining rows to zero. At least 99% of
elements must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)`;
all elements must meet the maximum absolute error limit:

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | 0.1 |
| BF16 | `2^-6` | `2^-6` | 1 |
| FP32 | `2^-10` | `2^-16` | 0.01 |

Padding zeros, unmodified gate and row-padding storage are compared exactly.
Cases use Qwen3.8-Flash-Next's 24 query heads and head dimension 256: widths
768/1536/3072/6144 for TP8/4/2/1. Rows cover single-token decode, MTP3 verification,
graph padding and chunked prefill, including empty inputs, partial/all/zero live
rows, extreme gate logits, independent row strides, graph replay and the real
registered custom op under fullgraph Dynamo tracing.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/models/qwen4_exp/test_qsa_graph_gate_rows.py
```

## Performance and JIT Validation

The external validation script `benchmark_qsa_sigmoid_mul.py` is supplied with
the PR review evidence; it is not a repository benchmark dependency. Run it with
an unused cache directory in a fresh process for the cold-cache audit:

```bash
TRITON_CACHE_DIR=/tmp/qsa-gate-audit-unique python /path/to/validation/benchmark_qsa_sigmoid_mul.py --output /tmp/qsa-gate-audit.json
```

The benchmark compares NPU graph latency against the original two-operation
PyTorch expression at BF16 width 768, using 100 calls per graph and seven timing
samples. This measures the gate, not model throughput or the full QSA bundle.

Direct A3 results on 2026-12-08 (r218, Triton 3.6.0, torch_npu 2.10.0.post7):

| Rows | PyTorch expression (us) | Fused gate (us) | Speedup |
| --- | --- | --- | --- |
| 1 | 1.8432 | 1.3026 | 1.415x |
| 4 | 2.0126 | 1.6430 | 1.225x |
| 32 | 3.8720 | 3.6674 | 1.056x |
| 128 | 5.8144 | 3.1696 | 1.834x |
| 4096 | 16.8480 | 16.9300 | 0.995x |

The largest measured case is approximately neutral (0.5% slower). The hardware
suite passed 105 cases; A5 hardware was not available for this validation and
is not claimed as tested. Full raw samples and environment are in the PR review
evidence, rather than inferred from model throughput.

White-box specialization assessment:

- `BLOCK_SIZE`, `BLOCK_ROWS` and `FLAT` are constexpr and follow the bounded
  decode/prefill and dense/strided tiling policy. The row path changes block width
  at width power-of-two boundaries; the flat path uses a fixed 8192 elements.
- Pointer dtype/alignment, scalar type/divisibility, row strides, target/compiler
  and effective compiler options can create distinct variants. The full tensor
  address is not a specialization key.
- `num_actual_tokens` and `rows` are runtime control flow with
  `do_not_specialize`: exact one, multiples of sixteen and other row values do
  not need separate variants within one tiling policy.
- Changing only the launch grid or tensor contents does not create a variant.
- The benchmark records actual Triton in-memory specialization keys, hashes and
  metadata. It separates startup TP8 shapes, a subsequent synthetic serving
  shape/valid-row sweep, and additional TP widths. It is not a GPQA trace.
  In the fresh-cache A3 run above, startup produced two variants (row and flat);
  the subsequent 48 serving combinations produced zero additional variants.
  The three additional TP widths produced three further variants. These are
  observed in-process JIT artifacts, not a count of model graph compilations.
- There is no explicit warmup-registry entry. The operator must be compiled
  before graph capture; eager launches remain lazy. The graph test and benchmark
  exercise pre-capture launches. A future bundle enabling additional dtypes,
  widths or layouts must assess and cover its corresponding variants; no global
  zero-serving-compilation guarantee is claimed for untested configurations.

Hardware results and model baseline comparisons are recorded in the PR
description, with their exact source and dependency scope. A standalone model
run with the optional QSA bundle absent does not validate the optimized model
branch, even though this operator is tested directly on an NPU.
