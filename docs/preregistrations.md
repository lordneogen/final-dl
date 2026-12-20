# Pre-registered hypotheses, analysis plan and negative-result candidates

Written after the data pipeline existed and **before** any test-set evaluation. Nothing here may be edited after the
test numbers are produced; corrections are added below with a date.

## Hypotheses (from the assignment)

- **H1 (main).** LoRA achieves higher exact-match accuracy than Few-shot Prompting, because it adapts model weights to
  the target schema instead of relying on in-context examples.
- **H2.** QLoRA reaches comparable exact-match accuracy to LoRA with lower peak GPU memory, at some cost in accuracy or
  speed caused by 4-bit quantization.

Main comparison: **best LoRA (rank selected on validation) vs Few-shot Prompting**, paired bootstrap over the same 300
test complaints, 10 000 resamples, 95 % percentile interval.

## Fixed before the first test run

| Decision | Value | Where it is fixed |
|---|---|---|
| Base model and revision | `Qwen/Qwen2.5-1.5B-Instruct`, revision pinned | `configs/model.yaml` |
| Few-shot example count | 5 | `configs/evaluation.yaml`, `configs/prompt_examples.yaml` |
| Decoding | greedy (`do_sample: false`), `max_new_tokens: 192` | `configs/model.yaml` |
| Rank selection | best validation exact-match, tie-break lower validation loss | `configs/lora.yaml` |
| Seeds | 42, 123, 2026 for LoRA and QLoRA | `configs/training.yaml` |
| Scoring | unparseable JSON scores zero on all four fields; out-of-taxonomy value = schema-invalid | `configs/evaluation.yaml` |
| Bootstrap | 10 000 resamples, own fixed seed 20261218 | `configs/evaluation.yaml` |
| Hallucination definition | invented brand / order number / date / amount; a polite generic apology is not a hallucination | `data/labeling_rules.md` |
| Latency protocol | batch size 1, 30 warmup requests excluded, mean/median/p95 on the RTX 3090 | `configs/evaluation.yaml` |

## Negative-result candidates (each one is a reportable finding, not a failure)

1. **QLoRA is slower than LoRA and saves only a few gigabytes.** On a 24 GB RTX 3090 a 1.5 B model occupies about
   3.1 GB in bf16 and about 0.9 GB in NF4, so both arms fit with a large margin and the memory saving is small in
   absolute terms, while dequantization on every step and at inference costs throughput. Metric that shows it: peak
   training memory, peak inference memory, training time, mean and p95 latency.
2. **Rank 32 is not better than rank 8.** With a few thousand training examples a higher-capacity adapter can overfit.
   Metric that shows it: validation exact-match and validation loss at rank 8 vs rank 32; also the train/validation
   loss gap.
3. **More epochs lower the training loss and reduce validation exact-match.** Metric that shows it: the epoch sweep
   (1, 2, 3 epochs) recorded as separate runs in the experiment log.
4. **Fine-tuning improves Russian more than Kazakh**, because the training pool is Russian-dominated. Metric that
   shows it: per-language exact-match accuracy for prompting vs LoRA.
5. **Synthetic examples raise the Valid JSON Rate but not Kazakh accuracy.** Metric that shows it: synthetic share in
   the training pool and per-language accuracy.

If any of these does not hold, it is reported as it is. The goal is a fair experiment, not a confirmed hypothesis.

## What will not be done

- No hyperparameter, prompt or configuration change after the locked test set has been evaluated.
- No seed chosen by test performance.
- No estimated or hand-filled number in the comparison table: every number is recomputed from `predictions/` by
  `src/evaluation/evaluate.py`.
- No synthetic example inside the test set, and no test source inside the training pool (enforced by disjoint source
  groups in `configs/sources.yaml` and checked by the leakage audit).
