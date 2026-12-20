# Comparison table (test split)

mean over seeds; interval columns are min-max over seeds

## Overall

| Method | Runs | Exact match (mean [min-max]) | Valid JSON | Schema valid | kk exact | ru exact | mixed exact | Hallucination | Latency mean ms | p95 ms | Peak train MB | Peak infer MB | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | 1 | 0.500 [0.500-0.500] | 0.824 [0.824-0.824] | 0.824 [0.824-0.824] | 0.250 | 0.613 | 0.167 | 0.062 | 5195 | 8169 | n/a | n/a | n/a |
| LoRA r=32 | 3 | 0.738 [0.737-0.739] | 0.971 [0.968-0.973] | 0.971 [0.968-0.973] | 0.623 | 0.792 | 0.519 | 0.082 | 5290 | 6432 | 16476 | 5534 | 10.4 |
| QLoRA 4-bit NF4 | 3 | 0.735 [0.732-0.737] | 0.981 [0.979-0.984] | 0.981 [0.979-0.984] | 0.610 | 0.792 | 0.546 | 0.095 | 8247 | 10017 | 16044 | 3680 | 14.0 |

## Paired bootstrap vs the prompting baseline

| Comparison vs prompting baseline | Mean difference | 95% CI (widest over seeds) | Crosses zero |
|---|---|---|---|
| LoRA r=32 | +0.2382 | [+0.2092, +0.2667] | no |
| QLoRA 4-bit NF4 | +0.2351 | [+0.2045, +0.2647] | no |

## Per language

| Method | Language | Items | Exact match (mean over seeds) | Valid JSON | Seeds |
|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | kk | 105 | 0.250 | 0.790 | 1 |
| Few-shot prompting (5 examples) | mixed | 9 | 0.167 | 1.000 | 1 |
| Few-shot prompting (5 examples) | ru | 260 | 0.613 | 0.831 | 1 |
| LoRA r=32 | kk | 105 | 0.623 | 0.924 | 3 |
| LoRA r=32 | mixed | 9 | 0.519 | 1.000 | 3 |
| LoRA r=32 | ru | 260 | 0.792 | 0.988 | 3 |
| QLoRA 4-bit NF4 | kk | 105 | 0.610 | 0.937 | 3 |
| QLoRA 4-bit NF4 | mixed | 9 | 0.546 | 1.000 | 3 |
| QLoRA 4-bit NF4 | ru | 260 | 0.792 | 0.999 | 3 |

## Per field

| Method | customer_request | language | problem_type | product |
|---|---|---|---|---|
| Few-shot prompting (5 examples) | 0.243 | 0.794 | 0.473 | 0.489 |
| LoRA r=32 | 0.642 | 0.955 | 0.643 | 0.712 |
| QLoRA 4-bit NF4 | 0.639 | 0.958 | 0.635 | 0.708 |
