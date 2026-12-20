# Small LLM Adaptation for Multilingual Customer Complaints

**Course:** DSSC5113 — Deep Learning  
**Project:** Option C — What is the cheapest way to adapt a small LLM?  
**Task:** Classify and process customer complaints written in Kazakh, Russian or mixed Kazakh-Russian.

---

# 1. Project Overview

The goal of this project is to investigate which adaptation method provides the best balance between prediction quality and computational cost for a small language model.

Three approaches will be compared:

1. **Few-shot Prompting** — the original model receives 3–5 examples inside the prompt.
2. **LoRA** — the model is fine-tuned using Low-Rank Adaptation.
3. **QLoRA** — the same LoRA configuration is trained with 4-bit quantization.

The model receives a customer complaint and returns a structured JSON object.
 head -n 1 data/raw/train/googleplay_train__kz.kkb.homebank.jsonl
head -n 1 data/test/worksheet_ru.jsonl
{"external_id": "dde51920-97f9-4ac0-a705-faf744007487", "group": "googleplay:kz.kkb.homebank", "language_hint": null, "meta": {"app_id": "kz.kkb.homebank", "app_name": "Halyk Kazakhstan", "ui_language": "kk"}, "published": "2026-12-17 07:48:56", "rating": 5, "reference": "https://play.google.com/store/apps/details?id=kz.kkb.homebank", "source_kind": "googleplay_review", "text": "жақсы, және маған ұнайды"}
{"external_id": "46fb95bb-eda7-46af-ac07-71c337459ef9", "hint_customer_request": [], "hint_problem_type": [], "hint_product": [], "language_rule": "ru", "needs_review": false, "published": "2026-12-17 16:20:02", "rating": 1, "rule_reason": "russian_markers_only", "source": {"group": "googleplay:kz.mobile.mgov", "kind": "googleplay_review", "reference": "https://play.google.com/store/apps/details?id=kz.mobile.mgov"}, "text": "очень плохое приложение которое может быть. Даже зайти не получается", "worksheet_id": "ws_0001"}
### Example input

```text
Мне пришёл повреждённый товар, хочу вернуть деньги.
```

### Expected output

```json
{
  "product": "electronics",
  "problem_type": "damaged",
  "customer_request": "refund",
  "language": "ru",
  "reply": "Приносим извинения за неудобства. Вы можете оформить возврат товара."
}
```

## Research Question

Which adaptation method — Few-shot Prompting, LoRA or QLoRA — provides the best balance between exact-match accuracy and computational cost when processing Kazakh, Russian and mixed-language customer complaints?

## Hypothesis

LoRA will achieve higher exact-match accuracy than Few-shot Prompting because it adapts model weights to the target task. QLoRA is expected to achieve comparable quality while requiring less GPU memory, although quantization may slightly reduce prediction quality.

---

# 2. Model Selection

The project will use an open-source instruction-tuned language model with no more than 1.5 billion parameters.

**Candidate:** Qwen2.5-1.5B-Instruct.

Why this model:

- It satisfies the 1.5B parameter limit.
- It supports instruction-based generation.
- It can be fine-tuned using LoRA.
- It can be quantized to 4-bit for QLoRA.
- It is small enough for experiments on a single GPU.

The exact model version and Hugging Face revision will be recorded in the configuration.

All three approaches must use the same base model.

### Model configuration

| Parameter | Value |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Maximum parameters | 1.5B |
| Task | Structured information extraction |
| Output | JSON |
| Languages | Kazakh, Russian, mixed |
| Fine-tuning methods | LoRA, QLoRA |
| LoRA ranks | 8 and 32 |
| Quantization | 4-bit NF4 for QLoRA |

The final model configuration will be selected using validation data only.

---

# 3. Dataset Collection

Data collection is one of the most important parts of the project.

No test dataset will be copied from another student or generated synthetically.

## 3.1 Dataset Structure

Every complaint must contain:

- Original complaint text.
- Product category.
- Problem type.
- Customer request.
- Language.
- Expected structured response.

Example:

```json
{
  "id": "complaint_001",
  "text": "Мне пришёл повреждённый телефон, хочу вернуть деньги",
  "product": "electronics",
  "problem_type": "damaged",
  "customer_request": "refund",
  "language": "ru",
  "reply": "Приносим извинения..."
}
```

## 3.2 Data Sources

Training data may come from:

- Public customer complaint datasets with appropriate licenses.
- Publicly available customer reviews and complaints.
- Manually written examples.
- Synthetic examples generated for training.

Every synthetic example must have:

```json
{
  "is_synthetic": true
}
```

Real examples must have:

```json
{
  "is_synthetic": false
}
```

All sources and licenses will be documented.

Personally identifiable information must be removed.

## 3.3 Own Test Dataset

The project will contain at least **300 manually collected real customer complaints**.

The test set will contain:

- Kazakh complaints.
- Russian complaints.
- Mixed Kazakh-Russian complaints.

A balanced distribution is preferred, for example:

| Language | Number of complaints |
|---|---:|
| Kazakh | 100 |
| Russian | 100 |
| Mixed | 100 |
| **Total** | **300** |

These numbers are the collection target, not a replacement for the assignment's minimum.

Each test example will be manually labeled.

The test set must:

1. Contain only real complaints.
2. Never contain synthetic examples.
3. Not contain examples taken from training sources.
4. Have duplicates removed.
5. Be committed to GitHub before model training.
6. Never be modified after the experiment results are produced.

The original raw complaints must also be preserved so they can be shown during the defense.

## 3.4 Train / Validation / Test Split

Suggested split:

| Dataset | Purpose | Target size |
|---|---|---:|
| Train | Model training | 70% of training data |
| Validation | Hyperparameter selection | 15% of training data |
| Test | Final evaluation | 300 real complaints |

The 300-complaint test set is collected separately and remains locked.

Training and validation data can include synthetic examples. Test data cannot.

Near-duplicates and complaints originating from the same source or author must remain in the same split.

## 3.5 Labeling Rules

Before labeling, define a fixed taxonomy.

### Product categories

```text
electronics
clothing
food
home
beauty
other
```

### Problem types

```text
damaged
wrong_item
late_delivery
missing_item
other
```

### Customer requests

```text
refund
replacement
repair
information
other
```

### Languages

```text
kk
ru
mixed
```

### Normalization rules

All three approaches must use identical normalization rules.

Examples:

- Convert category values to lowercase.
- Use only predefined category values.
- Do not accept alternative spellings of category labels.
- Normalize whitespace.
- Do not translate the original complaint before classification.
- Preserve the original language in the generated reply.
- Mixed-language complaints must be labeled `mixed`.

Ambiguous examples and their labeling decisions must be documented.

---

# 4. Experimental Design

The experiment consists of four stages.

## Stage 1 — Few-shot Prompting Baseline

Use the original pretrained model without fine-tuning.

Create a prompt containing:

- Task instructions.
- JSON schema.
- Allowed values.
- 3–5 labeled examples.
- The new customer complaint.

Example:

```text
You are a customer support assistant.

Analyze the complaint and return a valid JSON object.

Allowed problem_type:
damaged, wrong_item, late_delivery, missing_item, other

Allowed language:
kk, ru, mixed

Allowed customer_request:
refund, replacement, repair, information, other

Return only JSON.

Examples:
[3–5 labeled examples]

Complaint:
{complaint}
```

The model must return the same JSON structure for every input.

Save predictions for every test example.

This is the baseline against which improvements will be measured.

## Stage 2 — LoRA Fine-tuning

Fine-tune the selected base model using LoRA.

Two configurations will be evaluated:

| Configuration | LoRA Rank |
|---|---:|
| LoRA A | 8 |
| LoRA B | 32 |

The rank will be selected using validation performance.

Record:

- Number of trainable parameters.
- Total model parameters.
- Percentage of trainable parameters.
- Training loss.
- Validation loss.
- Training time.
- GPU memory consumption.

Keep the remaining training settings identical when comparing ranks.

After selecting the best rank, use that configuration for the main LoRA experiment.

## Stage 3 — QLoRA Fine-tuning

Repeat the selected LoRA configuration using 4-bit quantization.

Recommended configuration:

| Parameter | Value |
|---|---|
| Quantization | 4-bit |
| Quantization type | NF4 |
| Double quantization | Enabled |
| Compute dtype | BF16 or FP16, depending on hardware support |
| LoRA rank | Best rank selected on validation |
| Base model | Same as LoRA |

The purpose is to determine whether 4-bit quantization reduces GPU memory requirements without significantly reducing prediction quality.

## Stage 4 — Final Comparison

The final comparison contains:

1. Few-shot Prompting.
2. Best LoRA configuration.
3. QLoRA using the same selected rank.

All methods must use:

- The same test examples.
- The same output schema.
- The same allowed values.
- The same normalization rules.
- The same evaluation code.

The main comparison is **best LoRA versus Few-shot Prompting**.

QLoRA is an additional comparison of quality and computational efficiency.

---

# 5. Reproducibility and Random Seeds

The main comparison must be repeated with at least three random seeds.

Suggested seeds:

```python
SEEDS = [42, 123, 2026]
```

Run LoRA and QLoRA with all three seeds.

Use the same seed list for both methods.

For Prompting, use deterministic decoding where possible:

```python
do_sample = False
```

Record all runs, including failed experiments.

For each run, save:

- Seed.
- Model configuration.
- Training configuration.
- Training time.
- Validation metrics.
- Test predictions.
- GPU memory.
- Error information.

Report the mean and spread of the main metric across seeds.

Do not select a seed based on test performance.

---

# 6. Evaluation Metrics

## 6.1 Main Metric — Exact-match Accuracy

The main metric is exact-match accuracy averaged over four JSON fields:

1. `product`
2. `problem_type`
3. `customer_request`
4. `language`

For each complaint:

```python
field_accuracy = (
    correct_product
    + correct_problem_type
    + correct_customer_request
    + correct_language
) / 4
```

The final metric is the mean across all test complaints.

**Important:** If the generated output is invalid JSON, all four fields receive zero points.

The `reply` field is evaluated separately and is not part of the four-field main metric.

## 6.2 Field Accuracy

Calculate accuracy separately for each field.

| Field | Description |
|---|---|
| Product Accuracy | Correct product category |
| Problem Accuracy | Correct problem type |
| Request Accuracy | Correct customer request |
| Language Accuracy | Correct language label |

This helps identify which part of the task is most difficult.

## 6.3 Valid JSON Rate

Percentage of model outputs that can be parsed as valid JSON and satisfy the required schema.

```text
Valid JSON Rate =
Valid JSON Outputs / Total Outputs × 100
```

An output must:

- Be valid JSON.
- Contain all required fields.
- Have the correct data types.
- Follow the expected schema.

## 6.4 Hallucination Rate

Hallucination must be defined before evaluation.

A hallucination is an unsupported claim or invented information that is not present in the complaint.

Examples:

| Situation | Hallucination |
|---|---|
| Complaint says product arrived damaged; model identifies it as damaged | No |
| Complaint does not mention a brand; model invents a brand | Yes |
| Complaint requests a refund; model changes it to replacement | Yes |
| Model invents an order number | Yes |
| Model adds an unsupported delivery date | Yes |
| Model produces a polite generic apology | No |

For every prediction, manually inspect whether the output contains unsupported factual claims.

Calculate:

```text
Hallucination Rate =
Outputs with at least one hallucination / Total Outputs × 100
```

Keep a separate annotation file with the reason for each hallucination.

Do not count every incorrect classification as a hallucination. Classification errors and unsupported factual claims must be distinguished.

## 6.5 Paired Bootstrap — 95% Confidence Interval

The main comparison uses paired bootstrap over the same test complaints.

Compare:

```text
Best LoRA vs Few-shot Prompting
```

For every test complaint, calculate the difference between the two methods' field scores.

Then:

1. Sample test complaint indices with replacement.
2. Use the same sampled indices for both methods.
3. Calculate the mean score difference.
4. Repeat at least 10,000 times.
5. Calculate the 2.5th and 97.5th percentiles.

Report:

- Prompting accuracy.
- LoRA accuracy.
- Mean accuracy difference.
- 95% confidence interval.
- Whether the interval includes zero.

A confidence interval containing zero means the experiment does not establish a clear improvement at the corresponding confidence level.

Use the same saved predictions for every bootstrap calculation.

## 6.6 Computational Metrics

Measure the following:

**Peak GPU Memory**

Maximum GPU memory allocated during training and inference.

Report training and inference memory separately.

**Latency per Request**

Measure the time needed to process one complaint.

Report:

- Mean latency.
- Median latency.
- P95 latency.

Use the same hardware and generation settings.

**Training Time**

Measure the complete training duration for LoRA and QLoRA.

Prompting has no fine-tuning stage, so report training time as `0` and clarify that this means no model training was performed.

Also report:

- Model loading time.
- Inference time.
- GPU type.
- Batch size.
- Maximum input length.
- Maximum generated tokens.

---

# 7. Required Comparison Table

The final report must contain one table with all three approaches.

| Metric | Few-shot Prompting | LoRA | QLoRA |
|---|---:|---:|---:|
| Field Accuracy | TBD | TBD | TBD |
| Product Accuracy | TBD | TBD | TBD |
| Problem Accuracy | TBD | TBD | TBD |
| Request Accuracy | TBD | TBD | TBD |
| Language Accuracy | TBD | TBD | TBD |
| Valid JSON Rate | TBD | TBD | TBD |
| Hallucination Rate | TBD | TBD | TBD |
| Peak Training GPU Memory | N/A | TBD | TBD |
| Peak Inference GPU Memory | TBD | TBD | TBD |
| Mean Latency | TBD | TBD | TBD |
| P95 Latency | TBD | TBD | TBD |
| Training Time | 0 | TBD | TBD |
| Trainable Parameters | 0 | TBD | TBD |

Do not fill this table with estimated or fabricated results.

All numbers must come from actual experiments.

---

# 8. Multilingual Error Analysis

The model must be evaluated separately on three language groups.

## Kazakh

Investigate:

- Incorrect Kazakh language detection.
- Kazakh-specific vocabulary.
- Cyrillic spelling variations.
- Incorrect extraction of customer requests.
- Responses generated in Russian instead of Kazakh.

## Russian

Investigate:

- Incorrect product classification.
- Confusion between damaged and wrong products.
- Incorrect interpretation of refund requests.
- Unsupported information in generated replies.

## Mixed Kazakh-Russian

Investigate:

- Incorrect `mixed` classification.
- Model interpreting the entire complaint as only Kazakh or Russian.
- Loss of meaning when languages are mixed.
- Incorrect language of the generated reply.

## Error Categories

Every failed prediction should be assigned one or more error categories:

1. Language detection error.
2. Product classification error.
3. Problem classification error.
4. Customer request extraction error.
5. Invalid JSON.
6. Hallucinated information.
7. Incorrect or irrelevant reply.
8. Mixed-language understanding failure.

Create an error analysis table:

| Complaint ID | Language | Method | Expected | Predicted | Error Cause |
|---|---|---|---|---|---|
| 001 | kk | Prompting | damaged | wrong_item | Classification |
| 002 | ru | LoRA | refund | replacement | Request extraction |
| 003 | mixed | QLoRA | mixed | ru | Language detection |

Use real examples from saved predictions.

Analyze at least 10–15 representative errors in detail, ideally covering all three language groups.

---

# 9. Negative Results

The project must include at least one honest negative result.

Possible examples:

- LoRA rank 32 performs worse than rank 8.
- QLoRA requires less GPU memory but has lower accuracy.
- Fine-tuning improves Russian performance but does not improve Kazakh.
- LoRA improves classification but increases invalid JSON outputs.
- More training epochs reduce training loss but worsen validation performance.

For every negative result, explain:

1. What was expected.
2. What actually happened.
3. Which metric changed.
4. Why this might have happened.
5. What could be changed in a future experiment.

Do not hide failed runs.

---

# 10. Experiment Tracking

Every experiment must be recorded.

Use CSV or Weights & Biases.

Suggested `experiments/experiment_log.csv`:

| Run ID | Method | Rank | Seed | Epochs | Train Loss | Val Accuracy | GPU Memory | Training Time | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 001 | Prompting | - | 42 | 0 | - | TBD | TBD | 0 | Completed |
| 002 | LoRA | 8 | 42 | 3 | TBD | TBD | TBD | TBD | Completed |
| 003 | LoRA | 32 | 42 | 3 | TBD | TBD | TBD | TBD | Completed |
| 004 | QLoRA | 8 | 42 | 3 | TBD | TBD | TBD | TBD | Completed |

The actual log must include every run, including failed runs.

---

# 11. Project Architecture

The project should be divided into independent modules.

```text
small-llm-adaptation/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── model.yaml
│   ├── training.yaml
│   ├── lora.yaml
│   ├── qlora.yaml
│   └── evaluation.yaml
│
├── data/
│   ├── raw/
│   │   ├── train/
│   │   └── validation/
│   │
│   ├── processed/
│   │   ├── train.jsonl
│   │   └── validation.jsonl
│   │
│   ├── test/
│   │   ├── complaints.jsonl
│   │   └── labels.jsonl
│   │
│   ├── data_sources.md
│   └── labeling_rules.md
│
├── src/
│   ├── data/
│   │   ├── collect.py
│   │   ├── validate.py
│   │   ├── normalize.py
│   │   └── split.py
│   │
│   ├── prompting/
│   │   ├── prompt_template.py
│   │   └── run_prompting.py
│   │
│   ├── training/
│   │   ├── train_lora.py
│   │   └── train_qlora.py
│   │
│   ├── inference/
│   │   ├── generate.py
│   │   └── json_parser.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       ├── bootstrap.py
│       ├── hallucination.py
│       ├── latency.py
│       └── error_analysis.py
│
├── experiments/
│   ├── experiment_log.csv
│   └── results/
│
├── predictions/
│   ├── prompting/
│   ├── lora/
│   └── qlora/
│
├── models/
│   ├── lora/
│   └── qlora/
│
├── reports/
│   ├── figures/
│   └── final_report.pdf
│
├── slides/
│   └── defense.pdf
│
└── demo/
    └── inference.py
```

Large model weights can be hosted separately, with download instructions and links in the repository.

Do not upload API keys, credentials or personal information.

---

# 12. Implementation Order

Follow this order to avoid invalidating the experiments.

## Phase 1 — Research and Dataset

- [ ] Define the research question.
- [ ] Write the hypothesis.
- [ ] Select the base model.
- [ ] Define the JSON schema.
- [ ] Fix allowed values.
- [ ] Write normalization rules.
- [ ] Define hallucination criteria.
- [ ] Collect training data.
- [ ] Collect at least 300 real test complaints.
- [ ] Manually label the test data.
- [ ] Remove duplicates.
- [ ] Verify language distribution.
- [ ] Document data sources and licenses.
- [ ] Create `labeling_rules.md`.
- [ ] Push the test set to GitHub.
- [ ] Save the commit hash.

**Important:** Commit the test set before starting model training. Do not modify it afterward.

## Phase 2 — Baseline

- [ ] Download the base model.
- [ ] Implement JSON generation.
- [ ] Implement Few-shot Prompting.
- [ ] Add 3–5 examples.
- [ ] Test on validation data.
- [ ] Fix generation settings.
- [ ] Save predictions.
- [ ] Measure baseline metrics.

## Phase 3 — LoRA

- [ ] Implement LoRA training.
- [ ] Train with rank 8.
- [ ] Train with rank 32.
- [ ] Compare validation results.
- [ ] Select the best rank.
- [ ] Record trainable parameters.
- [ ] Run the selected configuration with seeds 42, 123 and 2026.
- [ ] Save model weights.
- [ ] Save predictions and experiment logs.

## Phase 4 — QLoRA

- [ ] Implement 4-bit quantization.
- [ ] Use the same base model.
- [ ] Use the selected LoRA rank.
- [ ] Keep other training settings comparable.
- [ ] Train with seeds 42, 123 and 2026.
- [ ] Measure GPU memory.
- [ ] Measure training time.
- [ ] Save weights and predictions.

## Phase 5 — Final Evaluation

Only after all configurations and evaluation rules are finalized:

- [ ] Evaluate Prompting on the locked test set.
- [ ] Evaluate LoRA on the locked test set.
- [ ] Evaluate QLoRA on the locked test set.
- [ ] Calculate exact-match accuracy.
- [ ] Calculate field-level accuracy.
- [ ] Calculate valid JSON rate.
- [ ] Calculate hallucination rate.
- [ ] Calculate paired bootstrap confidence interval.
- [ ] Calculate mean and spread across seeds.
- [ ] Measure latency.
- [ ] Compare GPU memory.
- [ ] Compare training time.
- [ ] Save all test predictions.
- [ ] Generate final comparison tables.

Do not use test results to change hyperparameters, prompts or model configurations.

## Phase 6 — Error Analysis

- [ ] Analyze Kazakh errors.
- [ ] Analyze Russian errors.
- [ ] Analyze mixed-language errors.
- [ ] Group errors by cause.
- [ ] Select representative examples.
- [ ] Explain why the model fails.
- [ ] Document at least one negative result.

## Phase 7 — Reproducibility

- [ ] Pin Python dependencies.
- [ ] Record Python and library versions.
- [ ] Record GPU and hardware information.
- [ ] Save all configurations.
- [ ] Save all random seeds.
- [ ] Save experiment logs.
- [ ] Save test predictions.
- [ ] Provide model weight download instructions.
- [ ] Create a one-command inference demo.
- [ ] Verify that the repository works from a clean environment.

---

# 13. System Design

The project should demonstrate how the model could be used in a real customer support system.

## Inference Pipeline

```text
Customer Complaint
        |
        v
Input Validation
        |
        v
Language Detection
        |
        v
LLM
        |
        v
JSON Parsing
        |
        v
Schema Validation
        |
        v
Output Normalization
        |
        v
Hallucination / Safety Checks
        |
        v
Structured Result
        |
        v
Customer Support System
```

## Production Considerations

Explain the following during the defense.

### Deployment

The model can be deployed behind a REST API.

Example:

```text
POST /api/v1/complaints/analyze
```

Input:

```json
{
  "complaint": "Тауарым сынған болып келді, ақшамды қайтарыңыздар"
}
```

Output:

```json
{
  "product": "other",
  "problem_type": "damaged",
  "customer_request": "refund",
  "language": "mixed",
  "reply": "Кешірім сұраймыз..."
}
```

The actual output must follow the fixed taxonomy.

### Monitoring

Monitor:

- Request count.
- Average latency.
- P95 latency.
- Invalid JSON rate.
- Hallucination rate.
- Language distribution.
- GPU utilization.
- GPU memory.
- Model errors.

### Scaling

Possible approaches:

- Batch inference.
- GPU-based inference servers.
- Request queues.
- Multiple model replicas.
- Quantized inference.
- Caching for repeated requests where appropriate.

### Model Updates

New real complaints can be collected and manually labeled.

Before retraining:

1. Validate labels.
2. Check for duplicates.
3. Keep test data isolated.
4. Create a new training dataset version.
5. Train a new model.
6. Evaluate it on an appropriate untouched evaluation set.
7. Deploy only after comparing against the previous model.

---

# 14. Deep Learning Theory Preparation

To reach 40 points, it is not enough to know how to execute the training script. You must be able to explain why the methods work.

Prepare explanations for these topics.

## Transformer Architecture

Understand:

- Tokenization.
- Embeddings.
- Positional information.
- Self-attention.
- Query, Key and Value.
- Multi-head attention.
- Feed-forward layers.
- Residual connections.
- Layer normalization.
- Autoregressive generation.

Be able to explain how the model converts input tokens into output tokens.

## LoRA

LoRA does not update all pretrained model weights.

Instead, it introduces trainable low-rank matrices.

Conceptually:

```text
W_new = W_original + BA
```

Where:

- `W_original` is the frozen pretrained weight matrix.
- `A` and `B` are trainable low-rank matrices.
- `r` is the rank.

Understand:

- Why most original weights remain frozen.
- Why rank affects the number of trainable parameters.
- Why rank 32 can perform differently from rank 8.
- Why LoRA reduces training memory requirements.

## QLoRA

Understand:

- Why the base model is quantized.
- What 4-bit quantization means.
- What NF4 is.
- What double quantization does.
- Why quantization reduces memory consumption.
- Why quantization may affect numerical precision.
- Why QLoRA can still train LoRA adapters.

## Loss Function

Explain the training objective.

For causal language modeling, the model learns to predict the next token.

The usual objective is cross-entropy loss:

```text
L = -Σ log P(target_token | previous_tokens)
```

Explain how the loss is calculated and why the training data must contain the expected JSON structure.

## Optimization

Understand:

- Gradient descent.
- Backpropagation.
- AdamW.
- Learning rate.
- Warmup.
- Weight decay.
- Batch size.
- Gradient accumulation.
- Overfitting.
- Training loss versus validation loss.

---

# 15. Final Deliverables

## GitHub Repository

The public repository must contain:

- [ ] Source code.
- [ ] Configuration files.
- [ ] Pinned requirements.
- [ ] Dataset and data sources.
- [ ] Own test dataset.
- [ ] Labeling rules.
- [ ] Experiment log.
- [ ] Saved predictions for every reported test result.
- [ ] Trained model weights or download links.
- [ ] Evaluation scripts.
- [ ] Reproducibility instructions.
- [ ] One-command inference demo.

## Final Report

The PDF report must be 1–2 pages.

Include:

1. Research question and hypothesis.
2. Dataset and collection process.
3. Model architecture.
4. Loss function.
5. Prompting, LoRA and QLoRA experiments.
6. Main comparison and confidence interval.
7. Results table.
8. Error analysis.
9. Negative result.
10. System design.

## Defense Slides

Maximum 5 slides.

Suggested structure:

**Slide 1 — Problem and Research Question**
- What problem is being solved?
- Why Kazakh and Russian complaints?
- Research question and hypothesis.

**Slide 2 — Dataset and Methodology**
- Dataset size.
- Language distribution.
- Labeling rules.
- Train/validation/test separation.
- Model architecture.

**Slide 3 — Experiments**
- Few-shot Prompting.
- LoRA rank comparison.
- QLoRA.
- Training configuration.

**Slide 4 — Results**
- Main comparison.
- Confidence interval.
- GPU memory.
- Latency.
- Error analysis.
- Negative result.

**Slide 5 — Conclusions and System Design**
- Which method performed best?
- Quality versus computational cost.
- Limitations.
- Production deployment.

---

# 16. Defense Preparation — 40/40

The defense lasts approximately 8–10 minutes.

The instructor evaluates not only the repository but also whether you understand the implementation, data and results.

Prepare answers to the following questions.

## Dataset Questions

1. How did you collect the complaints?
2. How did you manually label them?
3. How did you prevent data leakage?
4. Why is the test set independent?
5. How do you know there are no duplicates?
6. Why did you choose this language distribution?
7. Can you show the original complaints before labeling?

## Model Questions

1. Why did you select this particular model?
2. How does a Transformer work?
3. What is self-attention?
4. What is LoRA?
5. Why does LoRA use low-rank matrices?
6. What is the difference between LoRA and QLoRA?
7. What does 4-bit quantization change?
8. What is the role of rank?
9. Why did you select this rank?
10. What loss function did you use?

## Evaluation Questions

1. What does exact-match accuracy measure?
2. Why does invalid JSON receive zero for all four fields?
3. What is paired bootstrap?
4. Why do you need a confidence interval?
5. What does it mean if the interval includes zero?
6. How did you calculate hallucination rate?
7. How did you measure GPU memory?
8. Why is latency important?
9. Which language was the most difficult?
10. Where does your model fail?

## Live Demonstration

Be ready to:

- Run inference on a new complaint.
- Show the raw input.
- Show the generated JSON.
- Explain the JSON validation.
- Open a saved prediction.
- Recalculate a metric from saved predictions.
- Change a generation parameter and predict the effect.
- Explain a specific line of your training code.

## System Design Questions

1. How would you deploy this model?
2. How would you handle 1,000 requests per minute?
3. How would you monitor model quality?
4. How would you detect performance degradation?
5. How would you collect new training data?
6. How would you update the model?
7. What would happen if the model returned invalid JSON?
8. When would you use a larger model instead?

---

# 17. Final 40/40 Checklist

| Requirement | Target |
|---|---|
| Research question | Clearly defined |
| Hypothesis | Written before experiments |
| Open-source model | ≤ 1.5B parameters |
| Own real test dataset | At least 300 complaints |
| Manual labeling | Completed |
| Test set committed before training | Yes |
| Data leakage prevention | Documented |
| Few-shot baseline | 3–5 examples |
| LoRA | Implemented |
| LoRA rank comparison | 8 vs 32 |
| QLoRA | 4-bit implemented |
| Random seeds | At least 3 |
| Main comparison | LoRA vs Prompting |
| Exact-match accuracy | Calculated |
| Paired bootstrap | At least 10,000 resamples |
| 95% confidence interval | Reported |
| Valid JSON rate | Calculated |
| Hallucination rate | Defined and calculated |
| GPU memory | Measured |
| Latency | Measured |
| Training time | Measured |
| Language error analysis | kk / ru / mixed |
| Error analysis by cause | Completed |
| Negative result | Explained |
| Experiment log | All runs recorded |
| Saved test predictions | All reported results |
| Reproducibility | Documented |
| Inference demo | One command |
| Final PDF report | 1–2 pages |
| Slides | Maximum 5 |
| System design | Prepared |
| Deep learning theory | Prepared |

**The most important condition:** every number in the report must be reproducible from the saved predictions and experiment logs. The test set must remain untouched after its initial commit.

The goal is not necessarily to prove that LoRA wins. The goal is to conduct a fair experiment and explain what the evidence shows.

## Live monitoring and post-training web demo

The existing experiment container is unchanged in how it is started. The monitoring
stack runs independently and uses CPU only. No synthetic metrics are plotted.

```bash
# Start Grafana first so Prometheus captures the first training updates
docker compose up -d metrics prometheus grafana
docker compose up --no-build experiments
```

If the experiment image does not exist, use `docker compose up --build experiments`.
Grafana: http://localhost:3000, user `admin`, password `admin` (or set
`GRAFANA_PASSWORD` before first startup). Open **Deep Learning → Final DL | Training & Evaluation**.
Prometheus: http://localhost:9090. Both ports are loopback-only. Dashboard refresh is 5s.
The dashboard shows Trainer loss, eval loss (each evaluation epoch), learning rate,
gradient norm, training progress, PyTorch allocated/peak GPU memory in MiB, and prediction
progress and running valid JSON fraction. Exact-match, per-field and per-language accuracy
appear when the actual evaluation JSON is written. Valid JSON is not accuracy.
Training logs are emitted every configured logging_steps (plus first step).
Raw telemetry is stored in logs/live/*.jsonl; atomic *.json files contain latest values.
Prometheus retains sampled time series in its named volume; values between scrapes may
not be visible on the graph, but are retained in the raw event journal.
Completed runs remain in the dashboard; the run suffix distinguishes reruns.
A killed process may leave its last status marked running; check the stage status and logs.
Historical runs that lacked instrumentation only have completed eval results, not live curves.

Once training finishes, start the browser testing UI separately, not during training:

```bash
docker compose --profile demo up -d demo
```

Open http://localhost:8080. Select the baseline or any completed adapter found under
models/lora or models/qlora. Enter a new complaint, optionally select expected tags,
and view generated JSON, validation flags, reply, latency and per-input reference accuracy.
The app loads the selected model on demand and releases GPU memory after each request;
first request can take longer. Only the existing model configuration, prompt, and parser
are used. No training/test data are changed. No official test score is fabricated.
Stop the demo with `docker compose stop demo`.

The test set still needs manual labels and a frozen manifest for official test evaluation.
The web demo can be used independently of that formal evaluation.

Live validation diagnostics: the callback also calculates the project's field accuracy
and valid JSON rate on a fixed, random sample of 12 **validation** records after each evaluation
epoch, using real model generation. It never reads test labels. This is a small diagnostic,
not a replacement for the full validation or test score. All runs use the same sample
seed; set `live_validation_samples: 0` in configs/training.yaml to disable the additional
generation overhead. Training time and peak memory may include this diagnostic; use
identical settings across methods for comparisons.

Compatibility fixes included: use the requested LoRA rank, set the seed before adapter
initialization, use TRL 0.13's `max_seq_length` and Transformers EarlyStoppingCallback,
and serialize SFT examples via the model's chat template. QLoRA now honors the specified
training/validation file overrides. These fixes change SFT preparation relative to the
original non-working code, so compare only runs using the same updated implementation.

## RTX 3090 fast pipeline

The new inference code performs left-padded batched generation on a single GPU with
KV cache. It uses `DL_BATCH_SIZE=32` by default; CUDA OOM automatically halves
the batch and retries. Training uses batch 8 × gradient accumulation 4 (effective 32,
same as the original 4 × 8), four data-loader/tokenization workers, pinned memory,
and length bucketing. If training runs out of VRAM, change training.yaml back to
batch 4 × accumulation 8. The validation diagnostic uses batches of four.
The pipeline keeps GPU stages sequential (one 24 GB device), and runs independent
CPU evaluation/error analysis concurrently with the next GPU stage. Rank selection
still waits for all validation metrics. Stage logs stream into the Compose console.
Actual batch throughput, size, valid JSON and progress also appear in Grafana.

```bash
docker compose stop experiments demo
DL_BATCH_SIZE=32 docker compose up --build experiments
# Try 64 on an otherwise idle GPU; OOM fallback reduces it automatically.
DL_BATCH_SIZE=64 docker compose up --no-build experiments
```

A complete prediction file is published atomically. Interrupted prediction files
are not treated as complete; old predictions without the current batch metadata
are recomputed. Existing adapter results are preserved unless explicitly rerun.
Do not use the same output folder for multiple simultaneous experiment containers.
Batched request latency is the actual wall-clock batch response time, not a single
serial request's latency; amortized cost is stored separately per record. For
strict batch-1 latency comparisons use `DL_BATCH_SIZE=1` consistently across arms.
Old results collected under a different training schedule or batch size are not
directly comparable. No full training runs were benchmarked in the packaging
environment; actual speed depends on sequence lengths, model precision, and VRAM.

## Independent experiment IDs — pause, resume, switch

Use the host-side CLI (Python standard library only; no virtual environment required).
It stops the previous experiment gracefully before starting another one on the GPU.
A new experiment is completely separate: snapshots of data/configs, adapter weights,
checkpoints, predictions, reports, experiment CSV, logs and live telemetry.

```bash
# Interactive terminal selector
python3 -m scripts.experimentctl menu

# Generate a new unique ID and start training
python3 -m scripts.experimentctl new --build

# Or specify your own ID
python3 -m scripts.experimentctl new --id exp-002 --batch-size 32

# Stop the active training and keep its state
python3 -m scripts.experimentctl stop

# List saved experiments
python3 -m scripts.experimentctl list

# Resume the specific experiment (stops the current one first)
python3 -m scripts.experimentctl resume exp-002

# Continue the previous un-named experiment from the old project folders
python3 -m scripts.experimentctl resume legacy

# Stop training and open the inference demo for the chosen experiment
python3 -m scripts.experimentctl demo exp-002

# Follow training logs
docker compose logs -f experiments
```

The ID `legacy` uses the original project folders, so prior outputs are not lost.
Named experiments are saved under `runs/ID/`. Their settings and data are copied at
creation; changing the global configs or data later does not mutate an existing ID.
The CLI refuses to reuse an existing ID with new; explicitly use resume instead.
If the test set was absent at creation, manual labeling and locking is still required
inside that experiment's data/test before official test evaluation.

Grafana includes an **Experiment ID** dropdown; the exporter reports all experiment
directories plus legacy. The demo displays the selected ID and uses only its artifacts.
The GPU lock prevents two experiment containers from training at once.
The CLI uses Compose to control containers, not a browser-accessible Docker socket.

On pause, the runner forwards SIGTERM to the active stage. Inference keeps a validated
JSONL prefix and resumes at the next item/batch. Training saves adapter, optimizer,
scheduler, RNG and trainer state through the normal Trainer checkpoint procedure,
at epoch boundaries and every 25 optimizer steps, and requests a checkpoint on
graceful pause. Resume picks the latest apparently complete checkpoint. The 120-second
Compose grace period allows a safe boundary; an abrupt GPU crash, forced termination,
or interrupted checkpoint can only resume from an earlier complete checkpoint.
Completed stages are skipped. Old legacy incomplete predictions written before the
partial-file protocol are recomputed instead of falsely marked complete.
Do not use `--force` to resume; it intentionally restarts stages.

Status is recorded in experiment.json; after an abrupt system crash, the last status
may still show running until another resume. Use docker compose ps to confirm.
