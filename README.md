# Multilingual Customer Complaint Understanding with Qwen2.5: Few-shot, LoRA and QLoRA

**DSSC5113 — Deep Learning, Final Project (Option C)**  
**Student:** Kusanov Ramzes (25MD0224)  
**University:** Kazakhstan-British Technical University (KBTU)  
**Semester:** Fall 2026

[GitHub repository](https://github.com/lordneogen/final-dl) · [Hugging Face demo](https://huggingface.co/spaces/sellacio/final-dl-complaints)

## 1. Project overview

In this project, I investigate how a small instruction-tuned language model can understand customer complaints written in Russian, Kazakh and a mixture of the two languages. The task combines structured information extraction and customer-support response generation.

Instead of training a language model from scratch, I compare three approaches using the same pretrained model, Qwen2.5-1.5B-Instruct:

- **Few-shot prompting:** no weight updates; five examples are included in the prompt.
- **LoRA:** supervised fine-tuning using low-rank adapters while the pretrained weights remain frozen.
- **QLoRA:** low-rank adapter training with the base model loaded in 4-bit NF4 quantization.

I also investigate the effect of adding 500 synthetic training complaints, implement experiment tracking and checkpoint continuation, and provide an interactive interface for testing the model.

### Research question

Which adaptation method provides the best balance between structured prediction quality, generation speed and GPU memory consumption for multilingual customer complaints?

### Hypothesis

The working hypothesis is that supervised adapter training should improve structured prediction quality relative to few-shot prompting, while QLoRA should keep much of LoRA's quality with lower inference memory requirements. The synthetic-data experiment examines whether additional labeled examples improve generalization. These are the hypotheses investigated; the repository does not establish that a written hypothesis was publicly committed before the historical runs.

### Main findings

| Main test result | Few-shot | LoRA r=32 | QLoRA r=32 |
|---|---:|---:|---:|
| Mean four-field accuracy | 50.0% | **73.8%** | 73.5% |
| Valid JSON | 82.4% | 97.1% | **98.1%** |
| Single-request generation latency (validation benchmark) | **0.590 s** | 1.611 s | 2.420 s |
| Peak inference memory (batch 32) | Not recorded | 5,534 MB | **3,680 MB** |

LoRA achieved the highest average field accuracy. QLoRA achieved very similar quality with substantially lower inference memory, but it was slower on my RTX 3090. The few-shot baseline was fastest for individual requests, but it produced more invalid JSON and less accurate labels.

## 2. Task and output format

The input is a multilingual customer complaint. The output is a JSON object containing four classification fields and one generated reply:

```json
{
  "product": "delivery",
  "problem_type": "late_delivery",
  "customer_request": "information",
  "language": "ru",
  "reply": "Приносим извинения за задержку. Пожалуйста, уточните статус доставки в приложении."
}
```

This is an illustrative output, not a claimed prediction from a test record. The Russian reply means: "We apologize for the delay. Please check the delivery status in the app." Complaint texts and generated replies remain in the task languages; interface labels and documentation are in English.

| Field | Purpose |
|---|---|
| product | Product or service domain |
| problem_type | Main type of problem reported |
| customer_request | Action or information requested by the customer |
| language | Russian, Kazakh or mixed-language text |
| reply | Short, polite support response grounded in the complaint |

My expanded taxonomy includes 14 product categories, 15 problem types, 10 request types and three language labels. The machine-readable configuration is the authority for all allowed values.

<details>
<summary>Expanded taxonomy</summary>

- **Product:** electronics, clothing, food, home, beauty, furniture, automotive, banking, telecom, transport, software, marketplace, delivery, other.
- **Problem type:** damaged, wrong_item, late_delivery, missing_item, poor_quality, technical_issue, payment_issue, account_issue, high_price, poor_service, refund_issue, connection_issue, fraud, warranty_issue, other.
- **Customer request:** refund, replacement, repair, information, cancellation, compensation, technical_support, account_recovery, complaint, other.
- **Language:** kk, ru, mixed.

</details>

The four classification fields are scored against reference labels. The reply is not evaluated by exact textual matching because multiple reasonable support responses may exist. Instead, I inspect response grounding and hallucinations separately.

## 3. Data collection and preparation

### Data sources

The project collects real consumer reviews from:

- Google Play reviews for Kazakhstan, using Russian and Kazakh storefront queries.
- Apple App Store review feeds.
- Publicly accessible Hugging Face review/support datasets.

The collected domains include banking, telecommunications, marketplaces, transport, software and delivery. Each record retains source metadata where available, including the source group, original review identifier, reference URL, date and rating.

The historical collection inventory records **29,998 raw candidates**: 13,799 in the training pool and 16,199 in a separate candidate pool. These are raw counts, not the number of examples used for training. See [data sources and licenses](data/data_sources.md) and [labeling rules](data/labeling_rules.md). Public accessibility does not itself establish redistribution permission; the source-license limitations remain relevant.

### Preparation pipeline

```mermaid
flowchart TD
    A[Raw review collection] --> B[Normalize text and remove duplicates]
    B --> C[Prepare labeling candidates]
    C --> D[LLM-assisted annotation]
    C --> E[Regex smoke-test annotation]
    D --> F[Review, accept or reject]
    E --> G[Smoke-test data]
    F --> H[Group-aware train and validation splits]
    H --> I[Few-shot baseline and adapter experiments]
    I --> J[Evaluation on held-out data]
    I --> K[Checkpoint and experiment logs]
    K --> L[Prometheus and Grafana]
    J --> M[Local and Hugging Face demo]
```

The LLM annotator uses an OpenAI-compatible endpoint configured through environment variables. Its purpose is data preparation, not participation as an evaluated model. Regex annotation is a fast way to test whether the training pipeline works; it is not a substitute for reliable ground truth. Invalid drafts, failures and rejected examples are excluded from the accepted training dataset. The annotation workflow supports progress reporting, review CSVs and continuation after interruption.

The training and main holdout artifacts are marked as bulk-accepted LLM labels, not individual human annotations. I subsequently reviewed the separate 150-record dataset, as described below. I do not claim that AI-assisted annotation is equivalent to fully manual labeling.

## 4. Dataset sizes and experimental splits

| Split | Original experiment | Synthetic continuation |
|---|---:|---:|
| Real training samples | 1,740 | 1,740 |
| Synthetic training samples | 0 | 500 |
| Total training samples | **1,740** | **2,240** |
| Validation | 368 | 368 |
| Main held-out test | 374 | 374 |
| Total (excluding separate review set) | 2,482 | 2,982 |

The additional 500 examples make up 22.32% of the augmented training set. Validation and main test files are byte-identical between the two experiment directories. The original 1,740 training records are unchanged.

### Language distribution of the original splits

| Language | Train | Validation | Main test | Additional review test |
|---|---:|---:|---:|---:|
| Kazakh (kk) | 217 | 28 | 105 | 60 |
| Russian (ru) | 1,474 | 327 | 260 | 60 |
| Mixed (mixed) | 49 | 13 | 9 | 30 |
| Total | 1,740 | 368 | 374 | 150 |

The 150 additional real complaints are stored separately in [data/review/review.jsonl](data/review/review.jsonl). This set deliberately provides more mixed-language representation than the 374-record holdout. I have checked the 150 annotations following AI-assisted preparation. It is a separate evaluation set, not part of model training. Its sample distribution is designed for analysis rather than to estimate natural complaint prevalence.

### Test provenance and chronology

The 374-record main holdout was reserved from the broader training-source collection pool, with disjoint source groups across the actual train, validation and test files. It includes 166 App Store, 149 Google Play and 59 Hugging Face records. This is not the same as collecting the course-required own test exclusively from previously unseen collection sources. The additional 150-record review set addresses source-group separation more directly.

Both test files first appear in the repository's recorded commit `be3b2e7` on 20 December 2026 at 18:49:49 +05:00, after historical training and evaluations. Therefore, I cannot claim compliance with the requirement to publicly commit the test before training. I preserve the actual history and results and disclose this deviation. The main labels still contain `label_reviewed: false`; bulk acceptance is not evidence of individual manual annotation.

## 5. Data leakage audit

A post-hoc audit compared internal IDs, source groups, original and normalized texts, and character 5-gram Jaccard similarity across the archived experiment datasets. Near-duplicate threshold: 0.80. The text comparison was exhaustive across the listed split pairs at that threshold.

| Pair | Shared internal IDs | Exact normalized duplicates | Near duplicates (Jaccard ≥ 0.80) | Shared source groups |
|---|---:|---:|---:|---:|
| Train / Validation | 0 | 0 | 0 | 0 |
| Train / Main test | 0 | 0 | 0 | 0 |
| Validation / Main test | 0 | 0 | 0 | 0 |
| Train / Additional review test | 0 | 0 | 0 | 0 |
| Validation / Additional review test | 0 | 0 | 0 | 0 |
| Main test / Additional review test | 0 | 0 | 0 | 0 |
| Synthetic / Real train | 0 | 0 | 0 | 0 |
| Synthetic / Validation | 0 | 0 | 0 | 0 |
| Synthetic / Main test | 0 | 0 | 0 | 0 |
| Synthetic / Additional review test | 0 | 0 | 0 | 0 |
| Few-shot examples / Main test | N/A | 0 | 0 | N/A |
| Few-shot examples / Additional review test | N/A | 0 | 0 | N/A |

The audit found 12 unqualified external ID collisions across train, validation and main test. They belonged to different Hugging Face datasets with different text; the source-qualified IDs did not intersect. There are no exact normalized duplicates within any of the audited datasets.

The 18 training, seven validation, eight main-test and 16 additional-review source groups are disjoint as recorded in the source metadata. SHA-256 hashes of the main test complaints and labels match their stored manifests in both experiments.

**Conclusion:** no direct cross-split textual duplication or recorded source-group leakage was detected. This audit does not prove the absence of semantic paraphrases, shared authors, common underlying platforms, or overlap with the pretrained Qwen corpus. It also cannot establish earlier test publication or fully manual annotation.

## 6. Model and training methodology

### Base model

- Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- Architecture: causal decoder-only Transformer, pretrained and instruction-tuned.
- Pinned revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- Tokenization and chat templates retain the instruction, complaint and structured answer format.

Few-shot prompting constructs a prompt containing rules, the permitted categories, five examples and the current complaint. The fine-tuned methods use the same task without few-shot demonstrations during the reported adapter inference.

### Supervised fine-tuning

The training target is the structured assistant response. The language model learns to generate the reference response token by token through a causal next-token cross-entropy objective. Training and validation losses monitor optimization and generalization. Classification accuracy is calculated from parsed generated responses rather than directly from token-level loss.

### LoRA and QLoRA

For a pretrained linear layer with weight W, LoRA adds a low-rank update:

```text
W_effective = W_frozen + (alpha / r) × B × A
```

Only the adapter matrices are optimized. With QLoRA, the frozen base weights are stored in 4-bit NF4 format and the adapters are trained using higher-precision computation. Quantizing the frozen weights can reduce memory usage, but it does not guarantee faster inference.

| Configuration | Setting |
|---|---|
| LoRA ranks compared | 8 and 32 |
| Selected rank | 32 (selected using validation) |
| LoRA alpha | 2 × rank: 16 or 64 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| QLoRA quantization | 4-bit NF4, double quantization, bfloat16 compute |
| Training seeds | 42, 123, 2026 for selected rank |
| Few-shot baseline | One recorded run, seed 42 |
| Decoding | Greedy, do_sample=false |
| Max new tokens | 192 |
| Max sequence length | 768 in configuration |
| Original configured input limit | 512; prompting was later corrected to avoid truncating the instruction |

The original training configuration specifies three epochs, cosine scheduling, learning rate 2e-4, AdamW, gradient accumulation and gradient checkpointing. The run-specific configuration and saved trainer states should be used for exact reproducibility; configuration defaults can change during development.

| Adapter | Trainable parameters | Total parameters (reported for LoRA) | Trainable share |
|---|---:|---:|---:|
| LoRA rank 8 | 9,232,384 | 1,552,946,688 | 0.5945% |
| LoRA rank 32 | 36,929,536 | 1,580,643,840 | 2.3364% |
| QLoRA rank 32 | 36,929,536 adapter parameters | Quantized representation | Same adapter architecture |

Rank 8 was used for a validation ablation with one seed. Rank 32 was evaluated with three seeds for the final adapter comparison. The deterministic few-shot baseline has only one recorded run; the instructor's three-seed requirement for the main comparison must be clarified rather than treating three identical predictions as independent measurements.

## 7. Evaluation metrics

- **Mean four-field accuracy:** number of correct values among the four classification fields divided by four, averaged across test complaints. The original scripts label this metric `exact_match_accuracy`; it is not strict all-fields exact match.
- **Strict 4/4 accuracy:** percentage of complaints for which all four fields match the reference.
- **Valid JSON rate:** proportion of successfully parsed JSON outputs.
- **Schema validity:** proportion satisfying the expected output structure and allowed values.
- **Hallucination rate:** fraction of reviewed generated replies containing a fabricated or unsupported factual detail, such as a brand, date, amount or order number.
- **Latency:** synchronized generation time per request or batch, depending on the measurement protocol.
- **Peak GPU memory:** recorded peak allocated device memory, in the MB units used by the project.
- **Training time:** duration of adapter training.

The scoring implementation treats unparseable JSON as zero and compares parsed fields individually, including when a parsed result is schema-invalid. A strictly invalid-JSON-zero interpretation should be distinguished from that implementation when an invalid flag still accompanies parsed fields. The extra-metrics and comparison reports preserve the historical definitions. 

For the main comparison, the paired bootstrap resamples the same complaint-level paired scores 10,000 times, with seed 20261218 and 95% confidence. Intervals reported across multiple training seeds below are the widest observed per-seed intervals, not intervals calculated by treating all seeds and complaints as independent samples.

## 8. Validation results (368 complaints)

| Method | Runs | Mean four-field accuracy [seed min–max] | Valid JSON | Kazakh | Russian | Mixed |
|---|---:|---:|---:|---:|---:|---:|
| Few-shot | 1 | 55.5% | 85.1% | 27.7% | 58.9% | 28.8% |
| LoRA r=8 | 1 | 71.1% | 96.5% | 58.0% | 73.6% | 34.6% |
| LoRA r=32 | 3 | **74.5% [74.0–74.9]** | 97.0% | **65.2%** | **76.6%** | 41.0% |
| QLoRA r=32 | 3 | 73.9% [73.0–74.5] | **97.6%** | 62.2% | 76.1% | **44.2%** |

| Validation comparison against few-shot | Improvement | 95% paired bootstrap interval |
|---|---:|---:|
| LoRA r=32 | +19.00 pp | [+15.69, +22.15] pp |
| QLoRA r=32 | +18.43 pp | [+14.54, +21.81] pp |

I selected rank 32 based on validation performance: its mean accuracy is 3.4 percentage points higher than rank 8, at the cost of a larger adapter. The rank-8 result is a single-seed comparison, not a fully repeated ablation.

### Validation field accuracy

| Method | Product | Problem type | Customer request | Language |
|---|---:|---:|---:|---:|
| Few-shot | 49.2% | 49.2% | 36.1% | 87.5% |
| LoRA r=8 | 68.8% | 60.6% | 60.3% | 94.6% |
| LoRA r=32 | **72.7%** | **65.0%** | **65.2%** | **95.0%** |
| QLoRA r=32 | 72.0% | 64.9% | 63.9% | 94.8% |

Source: [validation comparison](runs/qwen-expanded-full-1/reports/comparison_validation.md).

## 9. Main holdout results (374 complaints)

### Overall results

| Method | Runs | Mean four-field accuracy [seed min–max] | Strict 4/4 | Valid JSON | Schema valid |
|---|---:|---:|---:|---:|---:|
| Few-shot | 1 | 50.0% | 8.29% | 82.4% | 82.4% |
| LoRA r=32 | 3 | **73.8% [73.7–73.9]** | **34.58%** | 97.1% | 97.1% |
| QLoRA r=32 | 3 | 73.5% [73.2–73.7] | 33.60% | **98.1%** | **98.1%** |

The strict 4/4 values come from the historical additional-metrics summary; the rounded four-field values come from the main comparison. They are intentionally not presented as the same metric.

### Statistical comparison

| Comparison | Mean difference | 95% paired bootstrap interval | Includes zero |
|---|---:|---:|---|
| LoRA minus few-shot | +23.82 pp | [+20.92, +26.67] pp | No |
| QLoRA minus few-shot | +23.51 pp | [+20.45, +26.47] pp | No |
| QLoRA minus LoRA | −0.31 pp | [−1.38, +0.76] pp | Yes |

The main stored results support a substantial improvement over prompting. The separate historical LoRA–QLoRA comparison does not provide clear evidence that their accuracy differs. These intervals do not eliminate test provenance limitations.

### Results by language

| Language | Test items | Few-shot | LoRA r=32 | QLoRA |
|---|---:|---:|---:|---:|
| Kazakh | 105 | 25.0% | **62.3%** | 61.0% |
| Russian | 260 | 61.3% | **79.2%** | **79.2%** |
| Mixed | 9 | 16.7% | 51.9% | **54.6%** |

| Language | Few-shot Valid JSON | LoRA Valid JSON | QLoRA Valid JSON |
|---|---:|---:|---:|
| Kazakh | 79.0% | 92.4% | 93.7% |
| Russian | 83.1% | 98.8% | 99.9% |
| Mixed | 100.0% | 100.0% | 100.0% |

Russian has the strongest field accuracy, consistent with the larger Russian training subset. Mixed-language accuracy remains lower. Nine mixed test examples are insufficient for strong claims about relative model performance in this subgroup.

### Field-level test accuracy

| Field | Few-shot | LoRA | QLoRA |
|---|---:|---:|---:|
| Product | 48.9% | **71.2%** | 70.8% |
| Problem type | 47.3% | **64.3%** | 63.5% |
| Customer request | 24.3% | **64.2%** | 63.9% |
| Language | 79.4% | 95.5% | **95.8%** |

Customer request is one of the hardest fields for the baseline. LoRA improves it by 39.9 percentage points. Language detection is the easiest field on the main holdout, but this result is influenced by the language distribution.

Source: [test comparison](runs/qwen-expanded-full-1/reports/comparison_test.md) and historical [additional metrics](runs/qwen-expanded-full-1/reports/extra_metrics/).

## 10. Hallucination evaluation

I distinguish valid JSON from factual reliability. A well-formed response can still contain unsupported facts. The review rubric flags invented brands, order IDs, dates, amounts or unsupported claims that an action has already been taken. Automated screening identifies potential issues; it is not a ground-truth hallucination classifier. The review workflow samples 50 complaints per evaluated arm and excludes invalid or empty replies from the annotated-reply denominator.

| Method | Recorded reviewed hallucination rate |
|---|---:|
| Few-shot | 6.2% |
| LoRA r=32 | 8.2% |
| QLoRA r=32 | 9.5% |

These values were reported after the review was applied. The final review CSV and corresponding evaluator output are the evidence for the individual denominators; the earlier archived report predates this applied review. The rates are not measured over all 374 test complaints. The review was AI-assisted and subsequently checked, rather than an independent blind human annotation experiment. 

Fine-tuning improved classification substantially, but did not automatically reduce hallucinations. This is a meaningful negative result. A support model should avoid promising refunds, delivery deadlines or actions it has not actually performed.

## 11. Single-request latency benchmark

I ran a separate benchmark with `DL_BATCH_SIZE=1` on 50 identical validation complaints for each method. Every saved record confirmed that both the requested and actual batch sizes were one. The model was loaded and warmed up before timing. The benchmark measures synchronized generation, not model loading, full HTTP latency or frontend rendering. P95 uses linear interpolation.

| Metric | Few-shot | LoRA r=32 | QLoRA r=32 |
|---|---:|---:|---:|
| Samples | 50 | 50 | 50 |
| Mean generation time | **589.60 ms** | 1,610.58 ms | 2,420.04 ms |
| Median | **565.85 ms** | 1,579.04 ms | 2,388.87 ms |
| P95 | **844.95 ms** | 2,146.46 ms | 3,435.79 ms |
| Minimum | 444.19 ms | 972.38 ms | 1,664.16 ms |
| Maximum | 1,032.61 ms | 2,417.23 ms | 3,781.86 ms |
| Generation-only requests/s | 1.696 | 0.621 | 0.413 |
| Valid JSON on benchmark | 76% (38/50) | **100% (50/50)** | 98% (49/50) |
| Mean generated tokens | 66.94 | 99.64 | 101.86 |

Few-shot is fastest, but generates shorter outputs and has the highest invalid-JSON rate in this benchmark. QLoRA is about 50.3% slower than LoRA here. The difference reflects both the execution path and generated output lengths; this benchmark is not an equal-length kernel microbenchmark.

Saved benchmark path: `runs/qwen-expanded-full-1/reports/latency_batch1/`.

### Batch-32 inference and training resources

These measurements are from the historical main comparison, not the batch-one latency experiment.

| Metric | Few-shot | LoRA r=8 (validation) | LoRA r=32 | QLoRA r=32 |
|---|---:|---:|---:|---:|
| Mean batch response time | 5,195 ms | 5,285 ms | 5,290 ms | 8,247 ms |
| Batch P95 | 8,169 ms | 6,252 ms | 6,432 ms | 10,017 ms |
| Peak training memory | — | 16,106 MB | 16,476 MB | 16,044 MB |
| Peak inference memory | — | 5,534 MB | 5,534 MB | 3,680 MB |
| Mean training duration | — | 10.5 min | 10.4 min | 14.0 min |

The rank-8 resource numbers are from validation because it is an ablation, not a final test arm. Batch response time is not singleton latency or amortized throughput. QLoRA reduces reported inference memory by about 33.5% compared with LoRA, while the training memory saving is much smaller (~2.6%) because activations and other training state still require memory.

## 12. Synthetic-data continuation

The aim of this additional experiment was to investigate whether continued supervised training on a combined dataset of 1,740 original complaints and 500 generated examples could improve generalization. I preserved the original experiment and used a new experiment ID, `qwen-synthetic-continued-002`, with unchanged validation and test data.

The continuation initializes compatible adapters from the original trained models, rather than treating old optimizer checkpoints as valid for a changed dataset. The old and new LoRA rank-32 seed-42 weight files have different SHA-256 hashes. A tensor comparison showed:

| Check | Result |
|---|---:|
| Old adapter tensors | 392 |
| New adapter tensors | 392 |
| Shared tensor names | 392 |
| Tensors with changed values | 392 |
| Maximum absolute weight difference | 0.0024228115 |

All 500 additional examples are marked synthetic and none appears in the held-out datasets according to the textual audit. 

### Additional 150-record evaluation: evidence and discrepancy

The archived before/after prediction exports were rechecked against the same 150 review labels. All three available exports (before, after and verified-after) yield the same four-field score under the historical per-parsed-field implementation, although their files and latency values differ:

| Metric | Before export | After export |
|---|---:|---:|
| Mean four-field accuracy | 54.67% | 54.67% |
| Accuracy with invalid-JSON flags scoring zero | 54.50% | 54.50% |
| Valid JSON | 99.33% | 99.33% |
| Strict 4/4, valid JSON required | 12.67% | 12.67% |
| Product | 44.00% | 44.00% |
| Problem type | 50.67% | 50.67% |
| Customer request | 43.33% | 43.33% |
| Language | 80.67% | 80.67% |

An earlier separately logged paired bootstrap comparison of 150 items, using 10,000 resamples, reported A=58.33%, B=53.50%, B−A=−4.83 pp and a 95% CI of [−7.33, −2.33] pp. These numbers cannot be reproduced from the available before/after prediction exports above; the exact identity of the A/B inputs needs verification before attributing the difference to synthetic continuation.

I therefore **do not claim that 500 synthetic examples improved accuracy or that the earlier bootstrap establishes a causal synthetic-data effect**. The continuation changed the model weights, but the available prediction exports do not establish a quality gain. A controlled real-only continuation with matched training steps and a fixed validation protocol would be needed to isolate the effect of synthetic data. The additional review test is not used to choose hyperparameters.

## 13. Error analysis and unsuccessful experiments

The experiments reveal several practical limitations:

- The mixed-language subgroup is especially difficult. On the additional balanced review set, the archived LoRA output has only 80.67% overall language accuracy, despite high language accuracy on the original, Russian-heavy holdout.
- Ambiguous complaints can mention several services, problems or requests. A single-label taxonomy forces one interpretation, which can lead to disagreements between reference labels and reasonable predictions.
- The original few-shot baseline produced 0% valid JSON and 0% four-field accuracy in its initial validation run. After correcting the prompting/generation setup, validation accuracy reached 55.5% and valid JSON reached 85.1%. The original unsuccessful outputs are preserved in `reports/prompting_before_fix/`.
- Early LoRA runs failed initially because the loss did not have a gradient function; another failed because evaluation did not return `eval_loss`. These failures helped identify the adapter-gradient and evaluation-label configuration issues.
- The synthetic continuation did not establish a reproducible improvement (Section 12).
- Better classification and valid JSON do not guarantee lower hallucination rates.

Stored [error-analysis CSVs](runs/qwen-expanded-full-1/reports/figures/) and saved predictions are useful for inspecting individual examples. Illustrative examples displayed in the demo must not be interpreted as a new unbiased accuracy estimate.

## 14. System architecture and engineering

```mermaid
flowchart LR
    A[Experiment ID and configuration] --> B[GPU training and inference in Docker]
    B --> C[Checkpoint and adapter storage]
    B --> D[Predictions and evaluation results]
    B --> E[Live loss and progress logs]
    E --> F[Metrics exporter]
    F --> G[Prometheus]
    G --> H[Grafana dashboards]
    C --> I[Local web inference]
    C --> J[Hugging Face demo adapter]
```

The engineering workflow provides:

- Experiment IDs with separate configs, datasets, checkpoints, predictions and results.
- Resume and stop controls; completed stages can be skipped when their artifacts are valid.
- Batched inference with adaptive batch reduction under GPU memory pressure and recovery of partial prediction outputs.
- GPU-aware stage scheduling and CPU data-processing workers. My reported training machine has one RTX 3090; this is not a multi-GPU distributed training claim.
- Experiment logs containing successes and failed runs.
- Live model-training and inference monitoring through a metrics exporter, Prometheus and Grafana.
- Local testing interface and a separate online Hugging Face demo.

LLM annotation and regex preparation are not competing evaluated models in the dashboard. Grafana is intended to monitor training loss, evaluation loss, learning rate, progress, generation metrics, speed and GPU resource measurements where emitted by the particular stage. A live score measured on a small validation sample should not be confused with the final held-out test score.

## 15. Repository structure

| Path | Purpose |
|---|---|
| `configs/` | Model, taxonomy, data sources, prompt, training and evaluation configuration |
| `data/raw/` | Raw review candidates, kept locally or preserved separately |
| `data/review/` | Additional 150-complaint review dataset |
| `labeling/` | Annotation drafts, review CSVs and preparation checkpoints |
| `src/data/` | Collection, normalization, language detection, deduplication, splitting and schema validation |
| `src/prompting/` | Few-shot templates and baseline inference |
| `src/training/` | SFT, LoRA, QLoRA, checkpointing and training callbacks |
| `src/inference/` | Model loading, batching, generation, parsing and resume |
| `src/evaluation/` | Scoring, bootstrap, latency, hallucination and error analysis |
| `src/reporting/` | Historical numerical summary and report utilities |
| `scripts/` | Preflight, experiment management, labeling and workflow orchestration |
| `eval/` | Additional review and evaluation utilities, where retained |
| `monitoring/` | Prometheus exporter and Grafana provisioning |
| `web/`, `demo/` | Local inference UI and serving logic |
| `runs/` | Per-experiment datasets, settings, results, predictions, logs and local adapter artifacts |
| `tests/` | Software tests |
| `docker/`, Dockerfile, Compose configuration | Reproducible container environment |

Main experiment: [qwen-expanded-full-1](runs/qwen-expanded-full-1/).  
Synthetic continuation: [qwen-synthetic-continued-002](runs/qwen-synthetic-continued-002/).

Large model weights may be excluded from Git. To reproduce trained-adapter inference on another machine, obtain the corresponding saved adapter and its tokenizer/configuration, verify the hash, and use the pinned base model revision. The single Hugging Face demo does not constitute a download source for all seven adapters.

## 16. Environment and reproducibility

My historical experiment environment was:

| Component | Version / hardware |
|---|---|
| Host | Arch Linux |
| GPU | NVIDIA GeForce RTX 3090 (24 GB) |
| NVIDIA driver | 595.71.05 |
| Container | pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime |
| Python | 3.11.10 |
| PyTorch | 2.5.1+cu124 |
| CUDA runtime | 12.4 |
| Transformers | 4.47.1 |
| PEFT | 0.14.0 |
| TRL | 0.13.0 |
| Accelerate | 1.2.1 |
| Datasets | 3.2.0 |
| BitsAndBytes | 0.45.1 |

See the [environment snapshot](runs/qwen-expanded-full-1/reports/env.txt) and pinned requirements.

### Set up the project

```bash
git clone https://github.com/lordneogen/final-dl.git
cd final-dl
nvidia-smi
docker compose build experiments
```

A working NVIDIA driver and NVIDIA Container Toolkit are required for the GPU container. Keep `.env` secrets private. The following are representative environment settings for the local annotation pipeline, not credentials:

```dotenv
LLM_BASE_URL=http://localhost:8000/v1
LLM_MODEL=your-local-model
DL_BATCH_SIZE=32
DL_CPU_WORKERS=3
```

Choose the actual API URL, model name and API credentials for the installed server; explicit API-upload consent and source-data privacy checks are required when using an external endpoint.

### Annotation and experiment lifecycle

Examples of the implemented CLI (use `--help` to check the installed revision):

```bash
# Small regex smoke test; use a fresh ID
python3 -m scripts.label_pipeline prepare --id smoke-new --mode regex --limit 128
python3 -m scripts.label_pipeline preview --id smoke-new
python3 -m scripts.label_pipeline start --id smoke-new --quick-regex

# LLM annotation; verify source permissions and text privacy first
python3 -m scripts.label_pipeline prepare --id label-new --mode llm --limit 128 --allow-api-upload
python3 -m scripts.label_pipeline preview --id label-new
```

Use the same ID and selection settings to resume interrupted preparation; changing the selection requires a new ID. Review and correct the generated annotation CSV before acceptance. Bulk acceptance is a convenience for drafts, not evidence of human annotation.

```bash
python3 -m scripts.experimentctl list
python3 -m scripts.experimentctl resume qwen-expanded-full-1
docker compose logs -f experiments
python3 -m scripts.experimentctl stop
```

Only resume an experiment when the existing datasets, adapters and stage artifacts are compatible. Do not overwrite reported results or repeatedly tune against the test set.

### Reproduce the singleton benchmark

Use an existing trained adapter and a fresh benchmark output path. Stop competing GPU processes and run one method at a time.

```bash
docker compose stop experiments demo

docker compose run --rm --no-deps \
  -e DL_EXPERIMENT_ID=qwen-expanded-full-1 -e DL_BATCH_SIZE=1 \
  -w /workspace/runs/qwen-expanded-full-1 --entrypoint python experiments \
  -m src.prompting.run_prompting \
  --input data/processed/validation.jsonl --out reports/latency_repeat/prompting.jsonl \
  --examples 5 --seed 42 --limit 50 --run-id latency-repeat-prompting

docker compose run --rm --no-deps \
  -e DL_EXPERIMENT_ID=qwen-expanded-full-1 -e DL_BATCH_SIZE=1 \
  -w /workspace/runs/qwen-expanded-full-1 --entrypoint python experiments \
  -m src.inference.run_adapter \
  --method lora --adapter-dir models/lora/rank32-seed42 \
  --input data/processed/validation.jsonl --out reports/latency_repeat/lora.jsonl \
  --rank 32 --seed 42 --examples 0 --limit 50 --run-id latency-repeat-lora

docker compose run --rm --no-deps \
  -e DL_EXPERIMENT_ID=qwen-expanded-full-1 -e DL_BATCH_SIZE=1 \
  -w /workspace/runs/qwen-expanded-full-1 --entrypoint python experiments \
  -m src.inference.run_adapter \
  --method qlora --adapter-dir models/qlora/rank32-seed42 \
  --input data/processed/validation.jsonl --out reports/latency_repeat/qlora.jsonl \
  --rank 32 --seed 42 --examples 0 --limit 50 --run-id latency-repeat-qlora
```

Before running a repeat, verify the output directory does not already contain results. Use the historical predictions to reproduce test metrics rather than generating fresh test predictions to select a model.

### Grafana and local demo

```bash
docker compose up -d metrics prometheus grafana
python3 -m scripts.experimentctl demo qwen-expanded-full-1
```

- Grafana: http://localhost:3000
- Prometheus: http://localhost:9090
- Local inference: http://localhost:8080

Ports can be changed in the environment settings. The local demo requires the selected adapter and sufficient model memory. The [Hugging Face Space](https://huggingface.co/spaces/sellacio/final-dl-complaints) is the separate hosted demo; its current runtime availability and exact deployed adapter should be verified before the defense.

## 17. Conclusions and limitations

The strongest overall method in my recorded main comparison is LoRA rank 32. Fine-tuning improves the mean four-field accuracy from 50.0% to 73.8% relative to prompting. QLoRA provides nearly the same score with 33.5% less peak inference memory, but slower generation on this hardware. Few-shot prompting is the fastest singleton method.

The study also demonstrates why a language model cannot be evaluated with a single score: valid JSON, classification correctness, factual grounding, latency and memory represent different objectives. The trade-off depends on the intended deployment constraints.

Important limitations remain:

1. The original holdout is not a fully compliant own test under the course provenance rule. Both test artifacts were published in Git after training; the later review set used AI-assisted annotation with manual checking.
2. The Russian-heavy training distribution and very small mixed-language main-test subgroup restrict generalization claims.
3. Only the selected adapter methods have three recorded training seeds; the few-shot baseline has one recorded deterministic run.
4. The data leakage audit does not establish absence of semantic or pretraining contamination.
5. Hallucination review is sample-based and AI-assisted; it is not a large independent human evaluation.
6. The synthetic-data comparison cannot be resolved causally from the available evidence; its historical bootstrap and current prediction exports disagree.
7. The singleton latency benchmark covers 50 validation requests on one GPU and measures generation only. It is not a production SLA.
8. Deployment availability, adapter-weight download links and source-license permissions must be checked separately.

These limitations do not invalidate the recorded numerical observations, but they constrain how strongly the results can be interpreted and how they satisfy the course rules.

## 18. Evidence and AI-use disclosure

I keep the historical [validation results](runs/qwen-expanded-full-1/reports/comparison_validation.md), [test results](runs/qwen-expanded-full-1/reports/comparison_test.md), [experiment log](runs/qwen-expanded-full-1/experiments/experiment_log.csv), predictions, run configurations, test manifests, additional review data, latency predictions and failed-run information as the evidence for this project.

AI assistance was substantial: I used ChatGPT for explanations, debugging.