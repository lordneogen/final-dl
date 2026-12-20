# Comparison table (validation split)

mean over seeds; interval columns are min-max over seeds

## Overall

| Method | Runs | Exact match (mean [min-max]) | Valid JSON | Schema valid | kk exact | ru exact | mixed exact | Hallucination | Latency mean ms | p95 ms | Peak train MB | Peak infer MB | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | 1 | 0.555 [0.555-0.555] | 0.851 [0.851-0.851] | 0.851 [0.851-0.851] | 0.277 | 0.589 | 0.288 | not run | 5434 | 7940 | n/a | n/a | n/a |
| LoRA r=8 | 1 | 0.728 [0.728-0.728] | 0.967 [0.967-0.967] | 0.967 [0.967-0.967] | 0.634 | 0.748 | 0.442 | not run | 5174 | 5862 | 16106 | 5534 | 5.1 |
| LoRA r=32 | 3 | 0.741 [0.740-0.743] | 0.970 [0.967-0.973] | 0.970 [0.967-0.973] | 0.616 | 0.764 | 0.436 | not run | 5336 | 6422 | 16476 | 5534 | 8.9 |
| QLoRA 4-bit NF4 | 3 | 0.742 [0.740-0.743] | 0.976 [0.970-0.978] | 0.976 [0.970-0.978] | 0.616 | 0.762 | 0.494 | not run | 8207 | 9722 | 16044 | 3680 | 11.9 |

## Paired bootstrap vs the prompting baseline

| Comparison vs prompting baseline | Mean difference | 95% CI (widest over seeds) | Crosses zero |
|---|---|---|---|
| LoRA r=32 | +0.1868 | [+0.1583, +0.2154] | no |
| QLoRA 4-bit NF4 | +0.1868 | [+0.1569, +0.2147] | no |

## Per language

| Method | Language | Items | Exact match (mean over seeds) | Valid JSON | Seeds |
|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | kk | 28 | 0.277 | 0.786 | 1 |
| Few-shot prompting (5 examples) | mixed | 13 | 0.288 | 0.769 | 1 |
| Few-shot prompting (5 examples) | ru | 327 | 0.589 | 0.859 | 1 |
| LoRA r=8 | kk | 28 | 0.634 | 1.000 | 1 |
| LoRA r=8 | mixed | 13 | 0.442 | 0.923 | 1 |
| LoRA r=8 | ru | 327 | 0.748 | 0.966 | 1 |
| LoRA r=32 | kk | 28 | 0.616 | 0.988 | 3 |
| LoRA r=32 | mixed | 13 | 0.436 | 0.897 | 3 |
| LoRA r=32 | ru | 327 | 0.764 | 0.971 | 3 |
| QLoRA 4-bit NF4 | kk | 28 | 0.616 | 0.988 | 3 |
| QLoRA 4-bit NF4 | mixed | 13 | 0.494 | 0.923 | 3 |
| QLoRA 4-bit NF4 | ru | 327 | 0.762 | 0.977 | 3 |

## Per field

| Method | customer_request | language | problem_type | product |
|---|---|---|---|---|
| Few-shot prompting (5 examples) | 0.361 | 0.875 | 0.492 | 0.492 |
| LoRA r=8 | 0.614 | 0.957 | 0.652 | 0.690 |
| LoRA r=32 | 0.648 | 0.949 | 0.637 | 0.731 |
| QLoRA 4-bit NF4 | 0.644 | 0.953 | 0.649 | 0.722 |
