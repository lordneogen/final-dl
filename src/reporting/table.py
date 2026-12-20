# Aggregate historical evaluation results and generate comparable result tables.
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from src.config import paths
from src.evaluation.bootstrap import summarise_seeds
from src.experiment_log import log_path
from src.log import get_logger

log = get_logger("report")

ARM_ORDER = ("prompting", "lora-8", "lora-32", "lora", "qlora")
ARM_LABELS = {
    "prompting": "Few-shot prompting (5 examples)",
    "lora-8": "LoRA r=8",
    "lora-32": "LoRA r=32",
    "lora": "LoRA (selected rank)",
    "qlora": "QLoRA 4-bit NF4",
}
CORE_METRICS = ("exact_match", "valid_json_rate", "schema_valid_rate", "latency_mean_ms", "latency_p95_ms")


def arm_key(result: dict[str, Any]) -> str:
    method = str(result["method"])
    rank = result.get("rank")
    if method == "lora" and rank:
        return f"lora-{int(rank)}"
    return method


def arm_label(key: str) -> str:
    return ARM_LABELS.get(key, key)


def load_results(results_dir: Path | None = None) -> list[dict[str, Any]]:
    directory = results_dir or paths().experiments / "results"
    results: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            log.warning("skipping unreadable results file %s: %s", path, error)
            continue
        if not {"run_id", "method", "seed", "split"} <= set(payload):
            log.warning("skipping %s: no run_id/method/seed/split metadata", path.name)
            continue
        results.append(payload)
    log.info("loaded %s result files from %s", len(results), directory)
    return results


def read_experiment_log() -> list[dict[str, str]]:
    path = log_path()
    if not path.exists():
        log.warning("experiment log %s does not exist yet", path)
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    log.info("read %s experiment log rows from %s", len(rows), path)
    return rows


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean_or_none(values: list[float]) -> float | None:
    return round(fmean(values), 6) if values else None


def _by_seed(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    per_seed: dict[str, dict[str, float]] = {}
    for row in rows:
        bucket: dict[str, float] = {
            "exact_match": float(row["exact_match_accuracy"]),
            "valid_json_rate": float(row["valid_json_rate"]),
            "schema_valid_rate": float(row["schema_valid_rate"]),
        }
        latency = row.get("latency") or {}
        if latency.get("mean_ms") is not None:
            bucket["latency_mean_ms"] = float(latency["mean_ms"])
        if latency.get("p95_ms") is not None:
            bucket["latency_p95_ms"] = float(latency["p95_ms"])
        per_seed[str(row["seed"])] = bucket
    return per_seed


def _languages(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = sorted({name for row in rows for name in (row.get("by_language") or {})})
    out: dict[str, Any] = {}
    for name in names:
        exact = [float(row["by_language"][name]["exact_match_accuracy"]) for row in rows if name in (row.get("by_language") or {})]
        valid = [float(row["by_language"][name]["valid_json_rate"]) for row in rows if name in (row.get("by_language") or {})]
        out[name] = {
            "count": (rows[0].get("by_language") or {}).get(name, {}).get("count"),
            "exact_match_mean": _mean_or_none(exact),
            "exact_match_min": round(min(exact), 6) if exact else None,
            "exact_match_max": round(max(exact), 6) if exact else None,
            "valid_json_rate_mean": _mean_or_none(valid),
            "seeds": len(exact),
        }
    return out


def _fields(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    names = sorted({name for row in rows for name in (row.get("field_accuracy") or {})})
    return {
        name: _mean_or_none(
            [float(row["field_accuracy"][name]) for row in rows if name in (row.get("field_accuracy") or {})]
        )
        for name in names
    }


def _bootstrap(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    blocks = [row["paired_bootstrap_vs_baseline"] for row in rows if row.get("paired_bootstrap_vs_baseline")]
    if not blocks:
        return None
    return {
        "seeds": len(blocks),
        "mean_difference": _mean_or_none([float(block["mean_difference"]) for block in blocks]),
        "ci_low": round(min(float(block["ci_low"]) for block in blocks), 6),
        "ci_high": round(max(float(block["ci_high"]) for block in blocks), 6),
        "includes_zero_any_seed": any(bool(block["includes_zero"]) for block in blocks),
    }


def _hallucination(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    blocks = [row["hallucination"] for row in rows if row.get("hallucination")]
    if not blocks:
        return None
    return {
        "seeds": len(blocks),
        "rate_mean": _mean_or_none([float(block["hallucination_rate"]) for block in blocks]),
        "annotated": sum(int(block.get("annotated") or 0) for block in blocks),
    }


def _training_stats(log_rows: list[dict[str, str]], key: str) -> dict[str, Any]:
    method, _, rank = key.partition("-")
    wanted_rank = rank or None
    matching = [
        row
        for row in log_rows
        if row.get("method") == method
        and (wanted_rank is None or str(row.get("rank") or "") == wanted_rank)
        and row.get("status") == "Completed"
        and row.get("training_time_s")
    ]
    if not matching:
        return {"training_runs": 0}
    return {
        "training_runs": len(matching),
        "training_time_s_mean": _mean_or_none([float(row["training_time_s"]) for row in matching]),
        "peak_train_memory_mb_max": max(
            _number(row.get("peak_train_memory_mb")) or 0.0 for row in matching
        ),
        "peak_inference_memory_mb_max": max(
            [
                _number(row.get("peak_inference_memory_mb")) or 0.0
                for row in log_rows
                if row.get("method") == method and row.get("peak_inference_memory_mb")
            ]
            or [0.0]
        ),
        "trainable_percent": _mean_or_none([float(row["trainable_percent"]) for row in matching if row.get("trainable_percent")]),
        "val_loss_mean": _mean_or_none([float(row["val_loss"]) for row in matching if row.get("val_loss")]),
    }


def build_comparison(
    results: list[dict[str, Any]],
    *,
    split: str,
    log_rows: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    arms: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        if result["split"] != split:
            continue
        arms.setdefault(arm_key(result), []).append(result)

    order = [key for key in ARM_ORDER if key in arms] + sorted(set(arms) - set(ARM_ORDER))
    if log_rows is None:
        log_rows = read_experiment_log()

    built: list[dict[str, Any]] = []
    for key in order:
        rows = sorted(arms[key], key=lambda row: int(row["seed"]))
        per_seed = _by_seed(rows)
        built.append(
            {
                "arm": key,
                "label": arm_label(key),
                "seeds": [int(row["seed"]) for row in rows],
                "runs": len(rows),
                "counts": [int(row.get("count") or 0) for row in rows],
                "summary": summarise_seeds(per_seed),
                "by_language": _languages(rows),
                "field_accuracy": _fields(rows),
                "bootstrap_vs_baseline": _bootstrap(rows),
                "hallucination": _hallucination(rows),
                "training": _training_stats(log_rows, key),
                "run_ids": [str(row["run_id"]) for row in rows],
            }
        )

    comparison = {"split": split, "arms": built, "mean_of_means_note": "mean over seeds; interval columns are min-max over seeds"}
    log.info("comparison built: split=%s arms=%s", split, [arm["arm"] for arm in built])
    return comparison


def missing_runs(results: list[dict[str, Any]], *, split: str, arms: list[str], seeds: list[int]) -> list[str]:
    present = {(arm_key(result), int(result["seed"])) for result in results if result["split"] == split}
    missing = [f"{arm}-s{seed}" for arm in arms for seed in seeds if (arm, seed) not in present]
    if missing:
        log.info("missing runs for split %s: %s", split, ", ".join(missing))
    return missing


def _fmt(value: float | None, *, digits: int = 3) -> str:
    if value is None:
        return "not run"
    return f"{value:.{digits}f}"


def _fmt_spread(summary: dict[str, Any], metric: str) -> str:
    entry = summary.get(metric)
    if not entry:
        return "not run"
    return f"{entry['mean']:.3f} [{entry['min']:.3f}-{entry['max']:.3f}]"


def comparison_rows(comparison: dict[str, Any]) -> list[list[str]]:
    header = [
        "Method",
        "Runs",
        "Exact match (mean [min-max])",
        "Valid JSON",
        "Schema valid",
        "kk exact",
        "ru exact",
        "mixed exact",
        "Hallucination",
        "Latency mean ms",
        "p95 ms",
        "Peak train MB",
        "Peak infer MB",
        "Train min",
    ]
    rows = [header]
    for arm in comparison["arms"]:
        summary = arm["summary"]
        training = arm["training"]
        languages = arm["by_language"]
        hallucination = arm.get("hallucination") or {}
        training_time = training.get("training_time_s_mean")
        rows.append(
            [
                arm["label"],
                str(arm["runs"]),
                _fmt_spread(summary, "exact_match"),
                _fmt_spread(summary, "valid_json_rate"),
                _fmt_spread(summary, "schema_valid_rate"),
                _fmt((languages.get("kk") or {}).get("exact_match_mean")),
                _fmt((languages.get("ru") or {}).get("exact_match_mean")),
                _fmt((languages.get("mixed") or {}).get("exact_match_mean")),
                _fmt(hallucination.get("rate_mean")),
                _fmt(summary.get("latency_mean_ms", {}).get("mean"), digits=0),
                _fmt(summary.get("latency_p95_ms", {}).get("mean"), digits=0),
                _fmt(training.get("peak_train_memory_mb_max"), digits=0) if training.get("training_runs") else "n/a",
                _fmt(training.get("peak_inference_memory_mb_max"), digits=0)
                if training.get("peak_inference_memory_mb_max")
                else "n/a",
                f"{training_time / 60.0:.1f}" if training_time else "n/a",
            ]
        )
    return rows


def bootstrap_rows(comparison: dict[str, Any]) -> list[list[str]]:
    rows = [["Comparison vs prompting baseline", "Mean difference", "95% CI (widest over seeds)", "Crosses zero"]]
    for arm in comparison["arms"]:
        block = arm.get("bootstrap_vs_baseline")
        if not block:
            continue
        rows.append(
            [
                arm["label"],
                f"{block['mean_difference']:+.4f}",
                f"[{block['ci_low']:+.4f}, {block['ci_high']:+.4f}]",
                "yes" if block["includes_zero_any_seed"] else "no",
            ]
        )
    if len(rows) == 1:
        rows.append(["no run used --baseline", "-", "-", "-"])
    return rows


def language_rows(comparison: dict[str, Any]) -> list[list[str]]:
    rows = [["Method", "Language", "Items", "Exact match (mean over seeds)", "Valid JSON", "Seeds"]]
    for arm in comparison["arms"]:
        for name, stats in sorted(arm["by_language"].items()):
            rows.append(
                [
                    arm["label"],
                    name,
                    str(stats.get("count") if stats.get("count") is not None else "n/a"),
                    _fmt(stats["exact_match_mean"]),
                    _fmt(stats["valid_json_rate_mean"]),
                    str(stats["seeds"]),
                ]
            )
    return rows


def field_rows(comparison: dict[str, Any]) -> list[list[str]]:
    names = sorted({name for arm in comparison["arms"] for name in arm["field_accuracy"]})
    rows = [["Method", *names]]
    for arm in comparison["arms"]:
        rows.append([arm["label"], *[_fmt(arm["field_accuracy"].get(name)) for name in names]])
    return rows


def _latency_pair(arm: dict[str, Any]) -> str:
    summary = arm["summary"]
    mean_ms = summary.get("latency_mean_ms", {}).get("mean")
    p95 = summary.get("latency_p95_ms", {}).get("mean")
    if mean_ms is None or p95 is None:
        return "not run"
    return f"{mean_ms:.0f} / {p95:.0f}"


def _training_pair(arm: dict[str, Any]) -> str:
    training = arm["training"]
    if not training.get("training_runs"):
        return "n/a"
    return f"{training.get('peak_train_memory_mb_max', 0):.0f} MB"


METRIC_ROWS: tuple[tuple[str, Any], ...] = (
    ("Exact match, mean over seeds", lambda arm: _fmt_spread(arm["summary"], "exact_match")),
    ("Valid JSON rate", lambda arm: _fmt_spread(arm["summary"], "valid_json_rate")),
    ("Schema-valid rate", lambda arm: _fmt_spread(arm["summary"], "schema_valid_rate")),
    ("Exact match kk", lambda arm: _fmt((arm["by_language"].get("kk") or {}).get("exact_match_mean"))),
    ("Exact match ru", lambda arm: _fmt((arm["by_language"].get("ru") or {}).get("exact_match_mean"))),
    ("Exact match mixed", lambda arm: _fmt((arm["by_language"].get("mixed") or {}).get("exact_match_mean"))),
    ("Hallucination rate", lambda arm: _fmt((arm.get("hallucination") or {}).get("rate_mean"))),
    ("Batch response mean / p95, ms", _latency_pair),
    ("Peak GPU memory, training", _training_pair),
    (
        "Peak GPU memory, inference",
        lambda arm: f"{arm['training']['peak_inference_memory_mb_max']:.0f} MB"
        if arm["training"].get("peak_inference_memory_mb_max")
        else "n/a",
    ),
    (
        "Trainable parameters, %",
        lambda arm: _fmt(arm["training"].get("trainable_percent"), digits=3)
        if arm["training"].get("trainable_percent") is not None
        else "n/a",
    ),
    (
        "Training time, min",
        lambda arm: f"{arm['training']['training_time_s_mean'] / 60.0:.1f}"
        if arm["training"].get("training_time_s_mean")
        else "n/a",
    ),
    ("Runs (seeds)", lambda arm: ", ".join(str(seed) for seed in arm["seeds"]) or "none"),
)


def vertical_table(comparison: dict[str, Any]) -> list[list[str]]:
    arms = comparison["arms"]
    header = ["Metric", *[arm["label"] for arm in arms]]
    rows = [header]
    for name, extractor in METRIC_ROWS:
        rows.append([name, *[str(extractor(arm)) for arm in arms]])
    return rows


def comparison_markdown(comparison: dict[str, Any]) -> str:
    blocks = [f"# Comparison table ({comparison['split']} split)", "", comparison["mean_of_means_note"], ""]
    for table_name, table in (
        ("Overall", comparison_rows(comparison)),
        ("Paired bootstrap vs the prompting baseline", bootstrap_rows(comparison)),
        ("Per language", language_rows(comparison)),
        ("Per field", field_rows(comparison)),
    ):
        blocks.append(f"## {table_name}")
        blocks.append("")
        blocks.append("| " + " | ".join(table[0]) + " |")
        blocks.append("|" + "|".join(["---"] * len(table[0])) + "|")
        for row in table[1:]:
            blocks.append("| " + " | ".join(row) + " |")
        blocks.append("")
    return "\n".join(blocks)


def write_comparison(comparison: dict[str, Any], *, out_dir: Path | None = None) -> dict[str, Path]:
    directory = out_dir or paths().reports
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"comparison_{comparison['split']}.json"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = directory / f"comparison_{comparison['split']}.md"
    md_path.write_text(comparison_markdown(comparison), encoding="utf-8")
    log.info("comparison written to %s and %s", json_path, md_path)
    return {"json": json_path, "markdown": md_path}


def average_exact_match(comparison: dict[str, Any], arm: str) -> float | None:
    for entry in comparison["arms"]:
        if entry["arm"] == arm:
            return entry["summary"].get("exact_match", {}).get("mean")
    return None


__all__ = [
    "arm_key",
    "average_exact_match",
    "build_comparison",
    "comparison_markdown",
    "comparison_rows",
    "field_rows",
    "language_rows",
    "load_results",
    "missing_runs",
    "read_experiment_log",
    "write_comparison",
]
