# Small LLM Adaptation for Multilingual Customer Complaints

DSSC5113 Deep Learning — Option C.

[Live Hugging Face demo](https://huggingface.co/spaces/sellacio/final-dl-complaints) ·
[Project plan](docs/PROJECT_PLAN.md) · [Submission checklist](docs/SUBMISSION_CHECKLIST.md)

## Research question

Which adaptation method gives the best trade-off between prediction quality and computational cost on Russian, Kazakh and mixed-language customer complaints?

The project compares few-shot prompting, LoRA and four-bit QLoRA using Qwen2.5-1.5B-Instruct.
The model predicts four categorical fields (product, problem_type, customer_request, language) and generates a short customer-support reply.

## Data and experimental protocol

The source inventory and annotation rules are in [data_sources.md](data/data_sources.md) and [labeling_rules.md](data/labeling_rules.md).
The allowed values are defined by the experiment's [taxonomy](runs/qwen-expanded-full-1/configs/taxonomy.yaml).
Training, validation and final test artifacts are stored separately. The original test material, its labels and checksums are in [the test directory](runs/qwen-expanded-full-1/data/test/).

The stored main experiment has 368 validation records and 374 test records (105 kk, 260 ru, 9 mixed).
These counts do not by themselves establish independence or manual annotation. The current public commit history does not establish that the test was published before the historical training runs. Manual review, provenance, deduplication and the chronology must be verified and discussed honestly before submission. Do not rewrite the test or its history after evaluation.

The main run is [qwen-expanded-full-1](runs/qwen-expanded-full-1/); the separate synthetic-data continuation is [qwen-synthetic-continued-002](runs/qwen-synthetic-continued-002/). Do not mix their metrics or use test results to choose a model.

## Recorded outcomes

Historical stored test results from the main run:

| Method | Runs | Mean four-field accuracy | Strict 4/4 | Valid JSON |
|---|---:|---:|---:|---:|
| Few-shot prompting | 1 | 50.00% | 8.29% | 82.35% |
| LoRA r=32 | 3 | 73.82% | 34.58% | 97.06% |
| QLoRA 4-bit | 3 | 73.51% | 33.60% | 98.13% |

Source: [additional test metrics](runs/qwen-expanded-full-1/reports/extra_metrics/test/summary.md).
The course's main metric averages correctness across four fields; strict 4/4 requires all four to be correct. Valid JSON is not equivalent to accuracy. Few-shot prompting has one recorded deterministic run; the adapters use seeds 42, 123 and 2026.
The paired comparison QLoRA minus LoRA in field accuracy is -0.31 percentage points (95% CI [-1.38, +0.76]); this interval includes zero.

See the [validation comparison](runs/qwen-expanded-full-1/reports/comparison_validation.md), [test comparison](runs/qwen-expanded-full-1/reports/comparison_test.md), [run log](runs/qwen-expanded-full-1/experiments/experiment_log.csv), [saved predictions](runs/qwen-expanded-full-1/predictions/) and [extra metrics](runs/qwen-expanded-full-1/reports/extra_metrics/).
The additional 150-record review comparison is in [review_verified](review_verified/); it is separate from the main test. The synthetic-data outcome must be described with its actual comparison direction and provenance, without claiming causal improvement from a continuation alone.

## Repository map

| Path | Purpose |
|---|---|
| src/data, labeling, data | Collection, annotation, normalization, dataset evidence |
| src/training, configs | Model training and pinned experiment configuration |
| src/prompting, src/inference | Prompt construction, generation and JSON parsing |
| src/evaluation, eval | Metrics, error analysis and hallucination review |
| runs | Immutable experiment inputs, logs, predictions and summaries |
| scripts | Experiment management and post-hoc evaluation |
| monitoring, web, demo | Monitoring and demonstration |
| tests | Software tests |
| docs | Historical plan, provenance notes and submission checklist |

## Reproducing stored metrics

From the repository root, with the GPU-enabled Docker environment already configured:

```bash
docker compose run --rm --no-deps --entrypoint python experiments \
  -m scripts.extra_metrics --id qwen-expanded-full-1 --split test
```

This calculates additional metrics from the saved labels and predictions, without training. To inspect validation, replace the split with validation. Do not overwrite the existing comparison inputs.
The original experiment configuration and environment snapshot are in the run's configs and reports/env.txt. See the [historical project plan](docs/PROJECT_PLAN.md) for earlier execution instructions; verify current command options before use.

## Model weights and demonstration

The [online Space](https://huggingface.co/spaces/sellacio/final-dl-complaints) hosts a demonstration adapter. Its exact experiment ID and seed must be matched to the saved weights before reporting its performance.
The local repository excludes large weights by design. Before submission, add verified download links for the reported LoRA and QLoRA adapters, together with their rank, seed and SHA-256 values. Do not claim that a link to one Space provides all seven trained adapters.

## Limitations and remaining checks

The mixed-language test subgroup has only nine records. The saved latency measurements are batch response times, not a new batch-size-one measurement. Confirm the manual hallucination review and its denominator, preserve negative results and failed runs, and document the checks on data independence and privacy. The report and defense slides are separate deliverables to be written and checked by the student.

See [the submission checklist](docs/SUBMISSION_CHECKLIST.md) for the remaining tasks and evidence. The AI-use declaration must accurately describe the actual assistance received and the student's verification.
