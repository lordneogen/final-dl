# Comparison table (validation split)

mean over seeds; interval columns are min-max over seeds

## Overall

| Method | Runs | Exact match (mean [min-max]) | Valid JSON | Schema valid | kk exact | ru exact | mixed exact | Hallucination | Latency mean ms | p95 ms | Peak train MB | Peak infer MB | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | 1 | 0.555 [0.555-0.555] | 0.851 [0.851-0.851] | 0.851 [0.851-0.851] | 0.277 | 0.589 | 0.288 | not run | 5306 | 7764 | n/a | n/a | n/a |
| LoRA r=8 | 1 | 0.711 [0.711-0.711] | 0.965 [0.965-0.965] | 0.965 [0.965-0.965] | 0.580 | 0.736 | 0.346 | not run | 5285 | 6252 | 16106 | 5534 | 10.5 |
| LoRA r=32 | 3 | 0.745 [0.740-0.749] | 0.970 [0.965-0.976] | 0.970 [0.965-0.976] | 0.652 | 0.766 | 0.410 | not run | 5287 | 6182 | 16476 | 5534 | 10.4 |
| QLoRA 4-bit NF4 | 3 | 0.739 [0.730-0.745] | 0.976 [0.970-0.984] | 0.976 [0.970-0.984] | 0.622 | 0.761 | 0.442 | not run | 8186 | 9881 | 16044 | 3680 | 14.0 |

## Paired bootstrap vs the prompting baseline

| Comparison vs prompting baseline | Mean difference | 95% CI (widest over seeds) | Crosses zero |
|---|---|---|---|
| LoRA r=32 | +0.1900 | [+0.1569, +0.2215] | no |
| QLoRA 4-bit NF4 | +0.1843 | [+0.1454, +0.2181] | no |

## Per language

| Method | Language | Items | Exact match (mean over seeds) | Valid JSON | Seeds |
|---|---|---|---|---|---|
| Few-shot prompting (5 examples) | kk | 28 | 0.277 | 0.786 | 1 |
| Few-shot prompting (5 examples) | mixed | 13 | 0.288 | 0.769 | 1 |
| Few-shot prompting (5 examples) | ru | 327 | 0.589 | 0.859 | 1 |
| LoRA r=8 | kk | 28 | 0.580 | 0.964 | 1 |
| LoRA r=8 | mixed | 13 | 0.346 | 0.769 | 1 |
| LoRA r=8 | ru | 327 | 0.736 | 0.972 | 1 |
| LoRA r=32 | kk | 28 | 0.652 | 0.988 | 3 |
| LoRA r=32 | mixed | 13 | 0.410 | 0.872 | 3 |
| LoRA r=32 | ru | 327 | 0.766 | 0.972 | 3 |
| QLoRA 4-bit NF4 | kk | 28 | 0.622 | 0.976 | 3 |
| QLoRA 4-bit NF4 | mixed | 13 | 0.442 | 0.897 | 3 |
| QLoRA 4-bit NF4 | ru | 327 | 0.761 | 0.979 | 3 |

## Per field

| Method | customer_request | language | problem_type | product |
|---|---|---|---|---|
| Few-shot prompting (5 examples) | 0.361 | 0.875 | 0.492 | 0.492 |
| LoRA r=8 | 0.603 | 0.946 | 0.606 | 0.688 |
| LoRA r=32 | 0.652 | 0.950 | 0.650 | 0.727 |
| QLoRA 4-bit NF4 | 0.639 | 0.948 | 0.649 | 0.720 |
