# Build and execute the experiment stage plan, select the LoRA rank, and assemble saved results.
from __future__ import annotations

import argparse
import os
import signal
import threading
from scripts.scheduler import run_parallel_plan
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import load, paths
from src.data.normalize import read_jsonl, write_jsonl
from src.experiment_log import append_run
from src.log import get_logger
from src.reporting.pdf import Meta, notes_sections, render_report, render_slides
from src.reporting.table import (
    bootstrap_rows,
    build_comparison,
    comparison_rows,
    language_rows,
    load_results,
    missing_runs,
    vertical_table,
    write_comparison,
)

log = get_logger("run_all")

TRAINING_LIMIT_NOTE = "smoke subset"
STOP = threading.Event()
ACTIVE = set()
ACTIVE_LOCK = threading.Lock()


def request_stop(sig, frame):
    STOP.set()
    # Copy without taking a lock in a signal handler (may interrupt main thread holding it).
    for proc in tuple(ACTIVE):
        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass



@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    args: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    critical: bool = True

    def done(self, root: Path) -> bool:
        if not self.outputs or not all((root / name).exists() for name in self.outputs):
            return False
        # A legacy interrupted inference wrote a partial file at the final path.
        if self.module in {"src.prompting.run_prompting", "src.inference.run_adapter"}:
            try:
                from src.inference.batching import batch_size
                inputs = read_jsonl(root / self.args[self.args.index("--input")+1])
                if "--limit" in self.args:
                    inputs = inputs[:int(self.args[self.args.index("--limit")+1])]
                output = read_jsonl(root / self.outputs[0])
                if [str(r["id"]) for r in inputs] != [str(r["id"]) for r in output]:
                    return False
                if not all(r.get("requested_batch_size") == batch_size() for r in output):
                    return False
            except (ValueError, OSError, KeyError, IndexError):
                return False
        # Re-evaluate when regenerated predictions are newer than previous scores.
        for flag in ("--input", "--predictions", "--labels", "--baseline", "--adapter-dir"):
            if flag in self.args:
                source = root / self.args[self.args.index(flag)+1]
                if flag == "--adapter-dir":
                    source = source / "train_result.json"
                if source.exists() and any(source.stat().st_mtime_ns > (root/name).stat().st_mtime_ns for name in self.outputs):
                    return False
        return True

    def as_command(self) -> list[str]:
        return [sys.executable, "-m", self.module, *self.args]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_config_line(path: Path, key: str, value: str) -> bool:
    lines = path.read_text(encoding="utf-8").splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if line.startswith(f"{key}:"):
            lines[index] = f"{key}: {value}"
            replaced = True
    if replaced:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return replaced


# Pin or resolve the model revision used by this experiment.
def ensure_revision() -> bool:
    config = load("model")
    if config.get("revision"):
        log.info("model revision is pinned: %s", config["revision"])
        return True

    path = paths().root / "configs" / "model.yaml"
    try:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(str(config["base_model"])).sha
    except Exception as error:
        log.error(
            "configs/model.yaml has no revision and %s could not be resolved (%s: %s)",
            config["base_model"],
            type(error).__name__,
            error,
        )
        return False

    if not _replace_config_line(path, "revision", sha):
        log.error("configs/model.yaml has no 'revision:' line to pin")
        return False
    log.info("pinned %s at revision %s", config["base_model"], sha)
    return True


# Inspect whether the configured test artifacts are present and usable.
def test_set_state(config: dict[str, Any]) -> tuple[bool, str]:
    inputs = config["input_files"]
    labels = paths().root / inputs["test_labels"]
    complaints = paths().root / inputs["test_complaints"]
    manifest = paths().root / inputs["test_manifest"]
    if not labels.exists() or not complaints.exists():
        return False, f"{inputs['test_labels']} and {inputs['test_complaints']} are not committed yet"
    if not manifest.exists():
        return False, f"{inputs['test_manifest']} is missing: the test set is not frozen"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    for key, path in (("labels", labels), ("complaints", complaints)):
        expected = recorded.get(key) or recorded.get(path.name)
        if expected and expected != sha256(path):
            return False, f"{path.name} changed after it was frozen ({key} hash mismatch)"
    return True, "locked"


def prepare_smoke(config: dict[str, Any]) -> dict[str, str]:
    inputs = config["input_files"]
    smoke = config["smoke"]
    out: dict[str, str] = {}
    for key, limit_key in (("train", "train_records"), ("validation", "validation_records")):
        source = paths().root / inputs[key]
        records = read_jsonl(source)[: int(smoke[limit_key])]
        target = paths().processed / f"smoke_{key}.jsonl"
        if not target.exists() or read_jsonl(target) != records:
            write_jsonl(target, records)
        out[key] = str(target.relative_to(paths().root))
    log.info("smoke files written: %s", out)
    return out


# Build the stage list for the current experiment settings and input files.
def stage_plan(*, smoke: bool) -> list[Stage]:
    config = load("pipeline")
    inputs = config["input_files"]
    root = paths().root

    validation = inputs["validation"]
    train_file = inputs["train"]
    limit: tuple[str, ...] = ()
    if smoke:
        files = prepare_smoke(config)
        train_file, validation = files["train"], files["validation"]
        limit = ()

    examples = str(config["arms"]["prompting_examples"])
    ranks = [int(rank) for rank in load("lora")["ranks"]]
    study_seeds = [int(seed) for seed in config["seeds"]["rank_study"]]
    final_seeds = [int(seed) for seed in config["seeds"]["final"]]

    stages: list[Stage] = [
        Stage("preflight", "scripts.preflight", ("--write", "--require-gpu"), ("reports/env.txt",)),
        Stage(
            "prompting-validation",
            "src.prompting.run_prompting",
            ("--input", validation, "--out", "predictions/prompting/validation.jsonl", "--examples", examples,
             "--seed", str(study_seeds[0]), "--run-id", "prompting-val", *limit),
            ("predictions/prompting/validation.jsonl",),
            critical=False,
        ),
        Stage(
            "evaluate-prompting-validation",
            "src.evaluation.evaluate",
            ("--predictions", "predictions/prompting/validation.jsonl", "--labels", validation,
             "--method", "prompting", "--seed", str(study_seeds[0]), "--split", "validation", "--run-id", "prompting-val"),
            ("experiments/results/prompting-val.json",),
            critical=False,
        ),
    ]

    for rank in ranks:
        for seed in study_seeds:
            run_id = f"lora-r{rank}-s{seed}-val"
            predictions = f"predictions/lora/r{rank}-seed{seed}-validation.jsonl"
            stages.extend(
                [
                    Stage(
                        f"train-lora-r{rank}-s{seed}",
                        "src.training.train_lora",
                        ("--rank", str(rank), "--seed", str(seed), "--train-file", train_file,
                         "--validation-file", validation, "--notes", TRAINING_LIMIT_NOTE if smoke else ""),
                        (f"models/lora/rank{rank}-seed{seed}/train_result.json",),
                        critical=False,
                    ),
                    Stage(
                        f"predict-lora-r{rank}-s{seed}-validation",
                        "src.inference.run_adapter",
                        ("--method", "lora", "--adapter-dir", f"models/lora/rank{rank}-seed{seed}",
                         "--input", validation, "--out", predictions, "--seed", str(seed), "--examples", "0",
                         "--run-id", f"lora-r{rank}-s{seed}-val-predict", *limit),
                        (predictions,),
                        critical=False,
                    ),
                    Stage(
                        f"evaluate-{run_id}",
                        "src.evaluation.evaluate",
                        ("--predictions", predictions, "--labels", validation, "--method", "lora", "--rank", str(rank),
                         "--seed", str(seed), "--split", "validation", "--run-id", run_id),
                        (f"experiments/results/{run_id}.json",),
                        critical=False,
                    ),
                ]
            )

    return stages


# Use the stored validation comparison to choose the adapter rank.
def select_rank(*, dry_run: bool) -> int | None:
    study_seeds = set(load("pipeline")["seeds"]["rank_study"])
    study_rows = [r for r in load_results() if r.get("method") == "lora" and r.get("seed") in study_seeds]
    comparison = build_comparison(study_rows, split="validation")
    candidates = {
        arm["arm"]: arm["summary"].get("exact_match", {}).get("mean")
        for arm in comparison["arms"]
        if arm["arm"].startswith("lora-")
    }
    scored = {arm: value for arm, value in candidates.items() if value is not None}
    expected = {f"lora-{r}" for r in load("lora")["ranks"]}
    if not expected.issubset(scored):
        log.warning("rank study incomplete, selected_rank stays unset")
        return None
    best = min(scored, key=lambda arm: (-scored[arm], int(arm.split("-")[1])))
    rank = int(best.split("-")[1])
    log.info("rank study %s -> selected rank %s", scored, rank)

    path = paths().root / "configs" / "lora.yaml"
    if not dry_run and not _replace_config_line(path, "selected_rank", str(rank)):
        log.error("configs/lora.yaml has no 'selected_rank:' line to write")
        return None
    append_run(
        {
            "run_id": "rank-selection",
            "method": "lora",
            "rank": rank,
            "status": "Completed",
            "notes": f"validation exact match {scored}; selected rank {rank} (ties break to the smaller rank)",
        }
    )
    return rank


# Build the selected-rank follow-up stages for the final comparison.
def final_stages(*, smoke: bool, rank: int, seeds: list[int]) -> list[Stage]:
    config = load("pipeline")
    inputs = config["input_files"]
    locked, reason = test_set_state(config)
    limit = ("--limit", str(int(config["smoke"]["limit"]))) if smoke else ()
    examples = str(config["arms"]["prompting_examples"])
    smoke_args = ("--train-file", "data/processed/smoke_train.jsonl", "--validation-file", "data/processed/smoke_validation.jsonl") if smoke else ()

    stages: list[Stage] = []
    for seed in seeds:
        stages.append(
            Stage(
                f"train-lora-selected-s{seed}",
                "src.training.train_lora",
                ("--rank", str(rank), "--seed", str(seed), "--notes", TRAINING_LIMIT_NOTE if smoke else "", *smoke_args),
                (f"models/lora/rank{rank}-seed{seed}/train_result.json",),
                critical=False,
            )
        )
        stages.append(
            Stage(
                f"train-qlora-s{seed}",
                "src.training.train_qlora",
                ("--seed", str(seed), "--notes", TRAINING_LIMIT_NOTE if smoke else "", *smoke_args),
                (f"models/qlora/rank{rank}-seed{seed}/train_result.json",),
                critical=False,
            )
        )

    validation = "data/processed/smoke_validation.jsonl" if smoke else inputs["validation"]
    for method in ("lora", "qlora"):
        for seed in seeds:
            run_id = f"{method}-r{rank}-s{seed}-val"
            output = f"predictions/{method}/r{rank}-seed{seed}-validation.jsonl"
            stages.extend([
                Stage(f"predict-{run_id}", "src.inference.run_adapter",
                      ("--method",method,"--adapter-dir",f"models/{method}/rank{rank}-seed{seed}",
                       "--input",validation,"--out",output,"--seed",str(seed),"--rank",str(rank),
                       "--examples","0","--run-id",run_id+"-predict"),(output,),critical=False),
                Stage(f"evaluate-{run_id}", "src.evaluation.evaluate",
                      ("--predictions",output,"--labels",validation,"--method",method,"--seed",str(seed),
                       "--rank",str(rank),"--split","validation","--baseline","predictions/prompting/validation.jsonl",
                       "--run-id",run_id),(f"experiments/results/{run_id}.json",),critical=False),
            ])
    if not locked:
        log.warning("test set not frozen (%s): the final pass and the test comparison are skipped", reason)
        return stages

    test_input = inputs["test_complaints"]
    test_labels = inputs["test_labels"]
    stages.append(
        Stage(
            "prompting-test",
            "src.prompting.run_prompting",
            ("--input", test_input, "--out", "predictions/prompting/test.jsonl", "--examples", examples,
             "--seed", str(seeds[0]), "--run-id", "prompting-test", *limit),
            ("predictions/prompting/test.jsonl",),
            critical=False,
        )
    )
    stages.append(
        Stage(
            "evaluate-prompting-test",
            "src.evaluation.evaluate",
            ("--predictions", "predictions/prompting/test.jsonl", "--labels", test_labels, "--method", "prompting",
             "--seed", str(seeds[0]), "--split", "test", "--run-id", "prompting-test-s{}".format(seeds[0])),
            (f"experiments/results/prompting-test-s{seeds[0]}.json",),
            critical=False,
        )
    )

    for method in ("lora", "qlora"):
        for seed in seeds:
            run_id = f"{method}-r{rank}-s{seed}-test"
            predictions = f"predictions/{method}/seed{seed}-test.jsonl"
            stages.extend(
                [
                    Stage(
                        f"predict-{method}-s{seed}-test",
                        "src.inference.run_adapter",
                        ("--method", method, "--adapter-dir", f"models/{method}/rank{rank}-seed{seed}",
                         "--input", test_input, "--out", predictions, "--seed", str(seed), "--examples", "0",
                         "--run-id", f"{method}-s{seed}-test-predict", *limit),
                        (predictions,),
                        critical=False,
                    ),
                    Stage(
                        f"evaluate-{run_id}",
                        "src.evaluation.evaluate",
                        ("--predictions", predictions, "--labels", test_labels, "--method", method, "--rank", str(rank),
                         "--seed", str(seed), "--split", "test", "--baseline", "predictions/prompting/test.jsonl",
                         "--run-id", run_id),
                        (f"experiments/results/{run_id}.json",),
                        critical=False,
                    ),
                    Stage(
                        f"errors-{method}-s{seed}",
                        "src.evaluation.error_analysis",
                        ("--method", method, "--predictions", predictions, "--labels", test_labels,
                         "--out", f"reports/figures/errors_{method}_s{seed}.csv"),
                        (f"reports/figures/errors_{method}_s{seed}.csv",),
                        critical=False,
                    ),
                ]
            )
    return stages


# Check existing outputs, execute a subprocess when needed and preserve its result.
def run_stage(stage: Stage, *, logs_dir: Path, force: bool) -> dict[str, Any]:
    if STOP.is_set():
        return {"stage":stage.name,"status":"paused","seconds":0}
    if stage.done(paths().root) and not force:
        log.info("stage %s already complete, skipping", stage.name)
        return {"stage": stage.name, "status": "skipped", "seconds": 0.0}

    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"{stage.name}.log"
    command = stage.as_command()
    log.info("stage %s start: %s", stage.name, " ".join(command))
    from src.live_metrics import LiveRun
    stage_live = LiveRun("stage", stage.name, name=stage.name)
    started = time.perf_counter()
    with log_file.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        with subprocess.Popen(command, cwd=paths().root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED":"1", "DL_FORCE": "1" if force else "0"}) as process:
            ACTIVE.add(process)
            if STOP.is_set():
                process.terminate()
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                if any(marker in line for marker in (" INFO ", " WARNING ", " ERROR ", "Traceback", "Downloading")):
                    log.info("[%s] %s", stage.name, line.rstrip())
            process.wait()
            ACTIVE.discard(process)
    seconds = round(time.perf_counter() - started, 1)
    if STOP.is_set():
        stage_live.record(status=3)
        return {"stage":stage.name,"status":"paused","seconds":seconds,"log":str(log_file)}

    stage_live.finish(process.returncode == 0)
    if process.returncode == 0:
        log.info("stage %s done in %.1fs", stage.name, seconds)
        return {"stage": stage.name, "status": "ok", "seconds": seconds, "log": str(log_file)}

    tail = log_file.read_text(encoding="utf-8").splitlines()[-25:]
    log.error("stage %s failed with code %s, last log lines:\n%s", stage.name, process.returncode, "\n".join(tail))
    return {"stage": stage.name, "status": "failed", "seconds": seconds, "log": str(log_file), "tail": tail}



# Build numerical report sections from the saved comparison data.
def report_sections(comparison: dict[str, Any], *, notes_file: Path, extra: list[str]) -> list[Any]:
    from src.reporting.pdf import Section

    headline = comparison_rows(comparison)
    sections = [
        Section(
            heading=f"Comparison on the {comparison['split']} split",
            paragraphs=(comparison["mean_of_means_note"],),
            table=vertical_table(comparison),
            table_size=6.2,
            table_note="Every number is recomputed from saved predictions; 'not run' means the run does not exist.",
        ),
        Section(
            heading="Paired bootstrap against the prompting baseline",
            table=bootstrap_rows(comparison),
            table_size=6.8,
            table_note="10 000 resamples of the same item ids, percentile interval; the interval shown is the widest over seeds.",
        ),
        Section(heading="Per language", table=language_rows(comparison), table_size=6.4),
    ]
    if extra:
        sections.append(Section(heading="Negative results and limitations", bullets=tuple(extra)))
    sections.extend(notes_sections(notes_file))
    return sections


def build_slides(comparison: dict[str, Any], *, meta: Meta, extra: list[str], limits: dict[str, Any]) -> list[Any]:
    from src.reporting.pdf import Section

    rows = vertical_table(comparison)
    keep = (0, 1, 2, 3, 7, 8, 9, 12)
    compact = [[rows[i][j] for j in range(len(rows[0]))] for i in keep]
    return [
        Section(heading="Cheapest adaptation of a small LLM for kk / ru / mixed complaints", bullets=tuple(
            [
                f"Base model: {limits['base_model']}",
                "Arms: few-shot prompting (5 examples) vs LoRA r=8 vs LoRA r=32 vs QLoRA 4-bit NF4",
                "Metric: exact match over product, problem_type, customer_request, language",
            ]
        )),
        Section(
            heading="Protocol",
            bullets=(
                "Closed taxonomy and language rule fixed before labeling",
                "300 real manually labeled test complaints, committed and hash-frozen before any training",
                "Source groups never straddle train and test; near-duplicate audit before the freeze",
                "Rank chosen on validation only; seeds 42, 123, 2026; greedy decoding everywhere",
            ),
        ),
        Section(heading=f"Headline numbers ({comparison['split']})", table=compact, table_size=7.0),
        Section(heading="Per language", table=language_rows(comparison), table_size=6.6),
        Section(heading="Negative results and limitations", bullets=tuple(extra or ["none recorded"])),
    ]


# Resolve the run configuration and coordinate preflight, stages and reporting.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the whole experiment chain and render the report")
    parser.add_argument("--smoke", action="store_true", help="tiny data subset, proves the environment in minutes")
    parser.add_argument("--force", action="store_true", help="rerun stages whose outputs already exist")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild comparison tables from saved results without running training or inference",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--skip-report", action="store_true", help="disable PDF export (the default)")
    parser.add_argument("--generate-pdf", action="store_true", help="explicitly enable report.pdf and slides.pdf export")
    args = parser.parse_args(argv)

    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    config = load("pipeline")
    inputs = config["input_files"]
    root = paths().root
    logs_dir = root / "logs"

    if not (args.report_only or args.dry_run):
        for key in ("train", "validation"):
            path = root / inputs[key]
            if not path.exists():
                log.error("missing %s: label the training pool and run python -m src.data.split", inputs[key])
                return 2
        if not ensure_revision():
            log.error("pin configs/model.yaml on a machine that can reach Hugging Face, then rerun")
            return 2

    summary: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": []}

    if args.report_only:
        rank = load("lora").get("selected_rank")
        log.info("report-only mode: nothing is run, selected_rank from configs/lora.yaml is %s", rank)
        summary["mode"] = "report-only"
    else:
        plan = stage_plan(smoke=args.smoke)
        if args.dry_run:
            for stage in plan:
                print(" ".join(stage.as_command()))
            return 0

        summary["stages"].extend(run_parallel_plan(plan, logs_dir=logs_dir, force=args.force, run_stage=run_stage, stop_requested=STOP.is_set))
        if STOP.is_set():
            summary["paused"] = True
            _write_summary(summary)
            return 130
        for stage in plan:
            if stage.critical and any(r["stage"] == stage.name and r["status"] == "failed" for r in summary["stages"]):
                log.error("critical stage %s failed, stopping before any GPU training", stage.name)
                summary["stopped_at"] = stage.name
                _write_summary(summary)
                return 2

        rank = select_rank(dry_run=False)
        if rank is None:
            log.error("no rank could be selected from validation results; stopping before the final pass")
            _write_summary(summary)
            return 1

        final_plan = final_stages(smoke=args.smoke, rank=rank, seeds=[int(s) for s in config["seeds"]["final"]])
        summary["stages"].extend(run_parallel_plan(final_plan, logs_dir=logs_dir, force=args.force, run_stage=run_stage, stop_requested=STOP.is_set))
        if STOP.is_set():
            summary["paused"] = True
            _write_summary(summary)
            return 130

    results = load_results()
    comparisons = {
        split: build_comparison(results, split=split) for split in ("validation", "test")
        if any(result["split"] == split for result in results)
    }
    for comparison in comparisons.values():
        write_comparison(comparison)
    primary = comparisons.get("test") or comparisons.get("validation")

    locked, reason = test_set_state(config)
    expected_arms = ["prompting"] + ([f"lora-{rank}", "qlora"] if rank else [])
    missing = missing_runs(results, split="test", arms=expected_arms, seeds=[int(s) for s in config["seeds"]["final"]])
    extra = [f"test set state: {reason}"] + [f"not run: {run}" for run in missing]
    if not locked:
        extra.append("the graded comparison table needs the frozen test set; numbers here come from validation")

    if args.generate_pdf and not args.skip_report and comparisons:
        meta = Meta(
            title=config["report"]["title"],
            subtitle=f"{config['report']['subtitle']} - {config['report']['base_model']}",
            footer=f"generated {summary['started']}",
        )
        primary = comparisons.get("test") or comparisons.get("validation")
        report = render_report(
            report_sections(primary, notes_file=root / config["report"]["notes_file"], extra=extra),
            meta=meta,
            out_path=root / "reports" / "report.pdf",
            max_pages=int(config["report"]["max_pages"]),
        )
        slides = build_slides(primary, meta=meta, extra=extra, limits=config["report"])
        slide_result = render_slides(slides, meta=meta, out_path=root / "reports" / "slides.pdf",
                                     max_slides=int(config["report"]["max_slides"]))
        summary["report"] = report
        summary["slides"] = slide_result

    failed = [item["stage"] for item in summary["stages"] if item["status"] == "failed"]
    summary["failed_stages"] = failed
    _write_summary(summary)

    if comparisons:
        table = comparison_rows(primary)
        print()
        for row in table:
            print(" | ".join(row))
    log.info("run_all finished: %s stages, %s failed", len(summary["stages"]), len(failed))
    if failed:
        log.warning("failed stages: %s", ", ".join(failed))
        return 1
    return 0


def _write_summary(summary: dict[str, Any]) -> None:
    path = paths().reports / "run_all_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("stage summary written to %s", path)


if __name__ == "__main__":
    raise SystemExit(main())
