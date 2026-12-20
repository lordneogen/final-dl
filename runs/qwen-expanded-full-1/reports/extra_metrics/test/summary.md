# Extra metrics — qwen-expanded-full-1 / test
Items: 374

All metrics in %. Mean ± population SD across observed seeds; — means only one seed.
Field mean is the existing project's average of four field scores.
Strict requires all four classification fields correct; Strict+schema also requires schema_valid.
Out-of-set excludes absent/null fields and unparsed JSON (separate bins in CSV).

| Method | Seeds | Field mean | Strict 4/4 | Strict+schema | Valid JSON | Schema valid | Out-of-set fields |
|---|---|---|---|---|---|---|---|
| lora-r32 | 42, 123, 2026 | 73.82 ± 0.11 | 34.58 ± 0.33 | 34.58 ± 0.33 | 97.06 ± 0.22 | 97.06 ± 0.22 | 0.40 ± 0.05 |
| prompting | 42 | 50.00 ± — | 8.29 ± — | 8.29 ± — | 82.35 ± — | 82.35 ± — | 4.34 ± — |
| qlora-r32 | 42, 123, 2026 | 73.51 ± 0.23 | 33.60 ± 0.13 | 33.60 ± 0.13 | 98.13 ± 0.22 | 98.13 ± 0.22 | 0.16 ± 0.03 |

Confusion matrices: rows = true classes; columns = predicted classes. Counts pooled over seeds.

## Paired bootstrap (QLoRA − LoRA, percentage points)
Matched seeds averaged per item, then paired item bootstrap (10,000 draws, 95% CI). The interval does not estimate uncertainty over training seeds.

| Comparison | Metric | Matched seeds | Difference | 95% CI | Includes zero |
|---|---|---|---|---|---|
| qlora-r32 − lora-r32 | field_mean | [42, 123, 2026] | -0.31 | [-1.38, +0.76] | True |
| qlora-r32 − lora-r32 | strict | [42, 123, 2026] | -0.98 | [-3.21, +1.34] | True |

## Recorded latency (not a new benchmark)

| Method | Seed | Batch sizes | Mean ms | p95 ms | Amortized mean ms |
|---|---|---|---|---|---|
| lora-r32 | 123 | [22, 32] | 5239.603 | 6339.216 | 166.868 |
| lora-r32 | 2026 | [22, 32] | 5203.551 | 6381.553 | 165.534 |
| lora-r32 | 42 | [22, 32] | 5425.954 | 6576.259 | 172.412 |
| prompting | 42 | [22, 32] | 5195.042 | 8169.423 | 164.54 |
| qlora-r32 | 123 | [22, 32] | 8215.979 | 10079.541 | 261.878 |
| qlora-r32 | 2026 | [22, 32] | 8194.553 | 9863.052 | 262.074 |
| qlora-r32 | 42 | [22, 32] | 8331.779 | 10108.898 | 265.57 |

Latency is recorded batch response time, not single-request latency. A fair hardware benchmark needs equal settings and a new timed run.
Peak memory remains in the existing experiment reports; no new GPU measurement is performed.
Skipped noncanonical results: none.
