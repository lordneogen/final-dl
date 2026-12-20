# Small LLM Adaptation — Few-shot Prompting vs LoRA vs QLoRA

Coursework for DSSC5113 (Deep Learning), Option C. `README.md` is the graded specification; this file is the
practical guide to running the project.

Task: a small instruction model turns a Kazakh / Russian / code-switched customer complaint into a fixed JSON object
(`product`, `problem_type`, `customer_request`, `language`, `reply`), and three adaptation methods are compared under
identical conditions.

## Two machines

| Work | Machine |
|---|---|
| Data collection, validation, splitting, labeling tools, all metric recomputation, report writing | any x86 box, Python 3.12, no GPU needed |
| Few-shot inference, LoRA and QLoRA training, GPU memory and latency measurement | the RTX 3090 (24 GB, Ampere), inside `docker compose up` |

The heavy local layer is intentionally CPU-only: the data and evaluation code needs nothing but the standard library
plus PyYAML (and fpdf2 for the PDF report), so it runs anywhere. Torch, transformers, peft, trl and bitsandbytes live
in the container image pinned by `requirements.txt`, which is why the GPU numbers and the environment record come from
one reproducible build rather than from whatever happens to be installed at home.

## One command on the 3090

The container carries the experiment environment only. The repository, the data and the results are bind-mounted, so
copying this directory to the GPU machine and running one command produces the graded artifacts in place:

```bash
docker compose up --build          # first run: builds the image, downloads the base model, runs the whole chain
```

It runs `python -m scripts.run_all`, which executes the fixed order as isolated subprocess stages
(`preflight` → prompting baseline on validation → LoRA r=8 and r=32 with validation evaluation → rank selection
written into `configs/lora.yaml` → LoRA and QLoRA on all seeds → the single pass over the frozen test set with the
paired bootstrap → error-analysis tables → comparison tables → `reports/report.pdf` and `reports/slides.pdf`), and then
prints the comparison table into the terminal. Outputs land in the copied repository:

| Path | Content |
|---|---|
| `predictions/<method>/*.jsonl` | one row per complaint: raw text, parsed JSON, latency, token counts |
| `experiments/results/*.json` | metrics of one run, including the bootstrap interval |
| `experiments/experiment_log.csv` | one row per run, failures included |
| `reports/comparison_<split>.{json,md}` | the comparison table, per-language and per-field tables |
| `reports/figures/errors_*.csv` | error analysis by category and language |
| `reports/report.pdf`, `reports/slides.pdf` | the 1-2 page report and the 5 slides |
| `reports/run_all_summary.json` | every stage with status and wall time |
| `logs/<stage>.log` | full log of each stage, for a failed run |

Useful variants:

```bash
docker compose --profile smoke up --build    # same chain on 64 training / 16 inference records: minutes, proves the image
docker compose run --rm shell                # interactive shell with the same mounts and GPU
python -m scripts.run_all --report-only      # CPU: rebuild tables, report and slides from saved predictions, run nothing
python -m scripts.run_all --dry-run          # print the planned commands and exit
python -m scripts.run_all --force            # rerun stages whose outputs already exist
```

Requirements on the GPU machine: an NVIDIA driver with Docker + `nvidia-container-toolkit`, and enough disk for the
base model, which is cached in `.cache/huggingface/` inside the project directory (so a rebuild does not re-download
it). `PUID`/`PGID` can be exported (`PUID=$(id -u) PGID=$(id -g)`) when the account is not uid 1000, otherwise results
would be written by another uid. The base image is overridable with
`docker compose build --build-arg BASE_IMAGE=...` if the pinned `pytorch/pytorch` tag is unavailable.

A stage that fails does not abort the run: the stage is recorded as `Failed` in the experiment log, the remaining
stages continue, and the tables print `not run` for the missing cells instead of an estimated number. Exit code is 0
only when every stage succeeded. `preflight` is the one critical stage: if CUDA is missing or the model revision is not
pinned, nothing is trained.

## Setup

```bash
uv venv --python 3.12
uv pip install pyyaml pytest fpdf2       # local work: data, evaluation, tests, report rendering
uv pip install torch --index-url https://download.pytorch.org/whl/cu124   # on the 3090
uv pip install transformers peft trl accelerate datasets bitsandbytes     # on the 3090
uv pip freeze > requirements.txt          # freeze on the machine that runs the experiments
```

Before the first GPU run:

```bash
python -m scripts.preflight --write --require-gpu
```

It reports Python, CUDA, GPU name and memory, bf16 support, library versions, disk space, pinned model revision and
the presence of every dataset file, and writes `reports/env.txt`. It exits non-zero if the model revision is not
pinned, a config is missing, or CUDA is unavailable.

Hugging Face blocks anonymous revision lookups from some networks, so `scripts/run_all.py` resolves and pins the
revision once, on the machine that can reach the hub, and writes it into `configs/model.yaml` before the first GPU
stage. Doing it by hand works too:

```bash
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen2.5-1.5B-Instruct').sha)"
```

## Order of work (the order is part of the method)

1. **Rules first.** `configs/taxonomy.yaml`, `data/labeling_rules.md`, `docs/preregistrations.md` are fixed before
   labeling.
2. **Collect raw candidates.**
   ```bash
   python -m src.data.collect googleplay --pool test_pool --out data/raw/test_candidates/googleplay_test.jsonl
   python -m src.data.collect appstore  --pool test_pool --out data/raw/test_candidates/appstore_test.jsonl
   python -m src.data.collect all       --pool train_pool --out data/raw/train/pool.jsonl
   python -m src.data.inventory data/raw/**/*.jsonl --out reports/raw_inventory.json
   ```
3. **Build the labeling worksheet and label by hand.**
   ```bash
   python -m src.data.worksheet --from data/raw/test_candidates/*.jsonl --language kk --out data/test/worksheet_kk.jsonl
   python -m src.data.worksheet --corrections data/test/corrections_kk.jsonl \
          --worksheet data/test/worksheet_kk.jsonl --out data/test/labels_part_kk.jsonl
   ```
   The worksheet carries the machine language guess and keyword hints; the human decides every field.
4. **Freeze the test set.** `data/test/labels.jsonl` + `data/test/complaints.jsonl` are committed and
   `data/test/MANIFEST.json` stores the SHA-256 of both files and the commit hash. **No training before this commit,
   no edits after the results exist.**
   ```bash
   python -m src.data.validate data/test/labels.jsonl --split test --against data/processed/train.jsonl
   ```
5. **Split the training pool** (group-aware: one source group never straddles two splits):
   ```bash
   python -m src.data.split data/processed/labeled_pool.jsonl --seed 42
   ```
6. **Few-shot baseline on validation** (5 examples, greedy decoding):
   ```bash
   python -m src.prompting.run_prompting --input data/processed/validation.jsonl \
          --out predictions/prompting/validation.jsonl --examples 5 --seed 42 --run-id prompting-val
   python -m src.evaluation.evaluate --predictions predictions/prompting/validation.jsonl \
          --labels data/processed/validation.jsonl --method prompting --seed 42 --split validation \
          --run-id prompting-val
   ```
   `scripts/run_all.py` does steps 6-10; the commands below are the same calls, for the defense and for a partial rerun.
7. **LoRA rank study, then seeds:**
   ```bash
   python -m src.training.train_lora --rank 8  --seed 42
   python -m src.training.train_lora --rank 32 --seed 42
   # write the winning rank into configs/lora.yaml: selected_rank
   python -m src.training.train_lora --rank <best> --seed 123
   python -m src.training.train_lora --rank <best> --seed 2026
   ```
8. **QLoRA with the selected rank:**
   ```bash
   python -m src.training.train_qlora --seed 42
   python -m src.training.train_qlora --seed 123
   python -m src.training.train_qlora --seed 2026
   ```
9. **Final test evaluation, once** (Prompting, best LoRA, QLoRA on the locked test set):
   ```bash
   python -m src.prompting.run_prompting --input data/test/complaints.jsonl \
          --out predictions/prompting/test.jsonl --examples 5 --seed 42 --run-id prompting-test
   python -m src.inference.run_adapter --method lora --adapter-dir models/lora/rank<best>-seed42 \
          --input data/test/complaints.jsonl --out predictions/lora/seed42-test.jsonl --seed 42 --examples 0 \
          --rank <best> --run-id lora-r<best>-s42-test-predict
   python -m src.evaluation.evaluate --predictions predictions/lora/seed42-test.jsonl --labels data/test/labels.jsonl \
          --baseline predictions/prompting/test.jsonl --method lora --rank <best> --seed 42 --split test \
          --run-id lora-r<best>-s42-test
   ```
   `--baseline` adds the paired bootstrap interval (10 000 resamples, same 300 test ids) to the result file.
   `--split` and `--run-id` are required: the comparison tables are built from the metadata inside the result files,
   never from file names.
10. **Error analysis:**
   ```bash
   python -m src.evaluation.error_analysis --method lora --predictions predictions/lora/seed42.jsonl \
          --labels data/test/labels.jsonl --annotations data/annotations/hallucination_lora.jsonl \
          --out reports/figures/errors_lora.csv
   ```

## What each part does

| Path | Role |
|---|---|
| `configs/taxonomy.yaml` | closed value sets and the mechanical language rule (single source of truth) |
| `configs/sources.yaml` | disjoint `test_pool` / `train_pool` source lists — the leakage control |
| `configs/{model,training,lora,qlora,evaluation}.yaml` | every experiment constant, incl. seeds and the bootstrap settings |
| `src/data/` | collection (App Store RSS, Google Play, HF rows API), normalization, language rule, schema validation, dedup, split, worksheet |
| `src/prompting/` | prompt template and the baseline runner |
| `src/training/` | SFT with prompt masking, LoRA and QLoRA entry points |
| `src/inference/` | generation with latency and token accounting, two-tier JSON parsing, adapter inference |
| `src/evaluation/` | exact-match and field metrics, paired bootstrap, hallucination screen, latency stats, error table |
| `src/pipeline.py` | the serving pipeline: input validation → language detection → model → parse → schema validation → normalization → hallucination screen |
| `src/experiment_log.py` | one CSV row per run, failures included |
| `src/reporting/` | comparison tables from saved predictions, and the PDF report and slide renderer |
| `scripts/run_all.py` | the whole chain as resumable stages, plus `--smoke`, `--report-only`, `--dry-run` |
| `Dockerfile`, `docker-compose.yml` | the pinned experiment environment and the one-command GPU run |
| `demo/inference.py` | one-command analysis of a single complaint |

## Demo

```bash
python demo/inference.py --text "Тауарым сынған болып келді, ақшамды қайтарыңыздар" --method prompting
python demo/inference.py --text "Мне прислали не тот товар" --method lora --adapter models/lora/rank32-seed42 --examples 0
```

Exit code 0 means the model output passed schema validation; the printed object includes the machine language guess,
the hallucination screen result and any warnings.

## Model weights

Base model `Qwen/Qwen2.5-1.5B-Instruct` is downloaded from Hugging Face at first use (revision pinned in
`configs/model.yaml`). Adapters are small; if they are not committed, they are published as an archive and
`models/lora/` and `models/qlora/` document the download link and SHA-256.

## Tests

```bash
python -m pytest -q
```

Covers taxonomy validation, test-set provenance rules, JSON parsing fallbacks and schema rejection, exact-match
math including the invalid-JSON zeroing, per-language aggregation, bootstrap determinism and the zero-interval case,
the language rule, deduplication and group-aware splitting.
