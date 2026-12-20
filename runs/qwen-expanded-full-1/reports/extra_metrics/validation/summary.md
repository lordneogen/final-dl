# Extra metrics — qwen-expanded-full-1 / validation
Items: 368

All metrics in %. Mean ± population SD across observed seeds; — means only one seed.
Field mean is the existing project's average of four field scores.
Strict requires all four classification fields correct; Strict+schema also requires schema_valid.
Out-of-set excludes absent/null fields and unparsed JSON (separate bins in CSV).

| Method | Seeds | Field mean | Strict 4/4 | Strict+schema | Valid JSON | Schema valid | Out-of-set fields |
|---|---|---|---|---|---|---|---|
| lora-r32 | 42, 123, 2026 | 74.50 ± 0.34 | 33.24 ± 0.68 | 33.24 ± 0.68 | 97.01 ± 0.44 | 97.01 ± 0.44 | 0.34 ± 0.06 |
| lora-r8 | 42 | 71.06 ± — | 29.62 ± — | 29.62 ± — | 96.47 ± — | 96.47 ± — | 0.34 ± — |
| prompting | 42 | 55.50 ± — | 9.51 ± — | 9.51 ± — | 85.05 ± — | 85.05 ± — | 3.53 ± — |
| qlora-r32 | 42, 123, 2026 | 73.94 ± 0.69 | 31.61 ± 1.26 | 31.61 ± 1.26 | 97.55 ± 0.59 | 97.55 ± 0.59 | 0.16 ± 0.12 |

Confusion matrices: rows = true classes; columns = predicted classes. Counts pooled over seeds.

## Paired bootstrap (QLoRA − LoRA, percentage points)
Matched seeds averaged per item, then paired item bootstrap (10,000 draws, 95% CI). The interval does not estimate uncertainty over training seeds.

| Comparison | Metric | Matched seeds | Difference | 95% CI | Includes zero |
|---|---|---|---|---|---|
| qlora-r32 − lora-r32 | field_mean | [42, 123, 2026] | -0.57 | [-1.63, +0.48] | True |
| qlora-r32 − lora-r32 | strict | [42, 123, 2026] | -1.63 | [-4.08, +0.72] | True |

## Recorded latency (not a new benchmark)

| Method | Seed | Batch sizes | Mean ms | p95 ms | Amortized mean ms |
|---|---|---|---|---|---|
| lora-r32 | 123 | [16, 32] | 5353.094 | 6375.653 | 172.601 |
| lora-r32 | 2026 | [16, 32] | 5424.668 | 6385.606 | 174.42 |
| lora-r32 | 42 | [16, 32] | 5082.346 | 5784.432 | 163.068 |
| lora-r8 | 42 | [16, 32] | 5284.568 | 6251.601 | 170.997 |
| prompting | 42 | [16, 32] | 5305.837 | 7764.376 | 168.778 |
| qlora-r32 | 123 | [16, 32] | 8310.755 | 9894.338 | 268.404 |
| qlora-r32 | 2026 | [16, 32] | 8082.836 | 9868.901 | 260.625 |
| qlora-r32 | 42 | [16, 32] | 8164.462 | 9880.265 | 263.548 |

Latency is recorded batch response time, not single-request latency. A fair hardware benchmark needs equal settings and a new timed run.
Peak memory remains in the existing experiment reports; no new GPU measurement is performed.
Skipped noncanonical results: none.
