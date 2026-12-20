# Comparison table (test split)

mean over seeds; interval columns are min-max over seeds

## Overall

| Method | Runs | Exact match (mean [min-max]) | Valid JSON | Schema valid | kk exact | ru exact | mixed exact | Hallucination | Latency mean ms | p95 ms | Peak train MB | Peak infer MB | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | 1 | 0.500 [0.500-0.500] | 0.824 [0.824-0.824] | 0.824 [0.824-0.824] | 0.250 | 0.613 | 0.167 | not run | 5082 | 8118 | n/a | n/a | n/a |
| LoRA r=32 | 3 | 0.716 [0.715-0.717] | 0.967 [0.963-0.971] | 0.967 [0.963-0.971] | 0.561 | 0.787 | 0.444 | not run | 5136 | 6277 | 16476 | 5534 | 8.9 |
| QLoRA 4-bit NF4 | 3 | 0.717 [0.711-0.723] | 0.979 [0.976-0.981] | 0.979 [0.976-0.981] | 0.561 | 0.786 | 0.537 | not run | 8287 | 9900 | 16044 | 3680 | 11.9 |

## Paired bootstrap vs the prompting baseline

| Comparison vs prompting baseline | Mean difference | 95% CI (widest over seeds) | Crosses zero |
|---|---|---|---|
| LoRA r=32 | +0.2157 | [+0.1872, +0.2433] | no |
| QLoRA 4-bit NF4 | +0.2170 | [+0.1832, +0.2500] | no |

## Per language

| Method | Language | Items | Exact match (mean over seeds) | Valid JSON | Seeds |
|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | kk | 105 | 0.250 | 0.790 | 1 |
| Few-shot prompting (5 examples) | mixed | 9 | 0.167 | 1.000 | 1 |
| Few-shot prompting (5 examples) | ru | 260 | 0.613 | 0.831 | 1 |
| LoRA r=32 | kk | 105 | 0.561 | 0.911 | 3 |
| LoRA r=32 | mixed | 9 | 0.444 | 0.926 | 3 |
| LoRA r=32 | ru | 260 | 0.787 | 0.991 | 3 |
| QLoRA 4-bit NF4 | kk | 105 | 0.561 | 0.937 | 3 |
| QLoRA 4-bit NF4 | mixed | 9 | 0.537 | 1.000 | 3 |
| QLoRA 4-bit NF4 | ru | 260 | 0.786 | 0.995 | 3 |

## Per field

| Method | customer_request | language | problem_type | product |
|---|---|---|---|---|
| Few-shot prompting (5 examples) | 0.243 | 0.794 | 0.473 | 0.489 |
| LoRA r=32 | 0.594 | 0.945 | 0.618 | 0.707 |
| QLoRA 4-bit NF4 | 0.593 | 0.949 | 0.631 | 0.695 |
