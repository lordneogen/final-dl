# Align predictions with reference labels and write the evaluation results.
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import config_value, load, paths
from src.data.normalize import read_jsonl
from src.evaluation.bootstrap import paired_bootstrap
from src.evaluation.hallucination import hallucination_rate
from src.evaluation.latency import latencies_from_predictions, latency_stats
from src.evaluation.metrics import aggregate, per_item_scores, score_items
from src.experiment_log import append_run
from src.log import get_logger

log = get_logger("evaluate")


def evaluate_run(
    predictions: list[dict],
    labels: list[dict],
    *,
    annotations: list[dict] | None = None,
) -> dict[str, Any]:
    evaluation_config = load("evaluation")
    items = score_items(predictions, labels)
    result = aggregate(items)
    result["latency"] = latency_stats(
        latencies_from_predictions(predictions),
        batch_size=max((int(p.get("batch_size", 1)) for p in predictions), default=1),
    )
    sizes = sorted({int(p.get("batch_size", 1)) for p in predictions})
    result["latency"]["actual_batch_sizes"] = sizes
    result["latency"]["measurement"] = "batch response time (each concurrent request)"
    if all("amortized_latency_ms" in p for p in predictions):
        from statistics import fmean
        result["latency"]["amortized_mean_ms"] = round(fmean(p["amortized_latency_ms"] for p in predictions), 3)
    result["per_item_scores"] = per_item_scores(items)

    from src.evaluation.hallucination import screen_reply, load_lexicons
    refs = {str(r["id"]):r for r in labels}
    lex = load_lexicons()
    screened = [screen_reply(str(r["id"]), str(r.get("method","unknown")), refs[str(r["id"])]["text"],
                  r["parsed"]["reply"], lexicons=lex).flagged for r in predictions
                if isinstance(r.get("parsed"),dict) and isinstance(r["parsed"].get("reply"),str)
                and "text" in refs[str(r["id"])]]
    if screened:
        result["hallucination_signal_rate"] = sum(screened)/len(screened)
        result["hallucination_screened_count"] = len(screened)
    if annotations:
        result["hallucination"] = hallucination_rate(annotations)

    return result


def compare_runs(
    baseline_scores: dict[str, float],
    candidate_scores: dict[str, float],
) -> dict[str, Any]:
    settings = config_value("bootstrap")
    result = paired_bootstrap(
        baseline_scores,
        candidate_scores,
        resamples=int(settings["resamples"]),
        seed=int(settings["seed"]),
        confidence=float(settings["confidence"]),
        difference_name="candidate_minus_baseline",
    )
    return result.to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved predictions")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--annotations")
    parser.add_argument("--baseline", help="predictions file of the baseline run for a paired bootstrap")
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", help="results json path, defaults to experiments/results")
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)

    predictions = read_jsonl(Path(args.predictions))
    labels = read_jsonl(Path(args.labels))
    annotations = read_jsonl(Path(args.annotations)) if args.annotations else None

    result = evaluate_run(predictions, labels, annotations=annotations)
    per_item = result.pop("per_item_scores")

    if args.baseline:
        baseline_predictions = read_jsonl(Path(args.baseline))
        baseline_items = score_items(baseline_predictions, labels)
        result["paired_bootstrap_vs_baseline"] = compare_runs(per_item_scores(baseline_items), per_item)

    result = {
        "run_id": args.run_id,
        "method": args.method,
        "rank": args.rank,
        "seed": args.seed,
        "split": args.split,
        "predictions": str(args.predictions),
        "labels": str(args.labels),
        **result,
    }
    out_path = Path(args.out) if args.out else paths().experiments / "results" / f"{args.run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("results written to %s", out_path)

    if not args.no_log:
        append_run(
            {
                "run_id": args.run_id,
                "method": args.method,
                "seed": args.seed,
                "test_exact_match": result["exact_match_accuracy"],
                "valid_json_rate": result["valid_json_rate"],
                "mean_latency_ms": result["latency"]["mean_ms"],
                "p95_latency_ms": result["latency"]["p95_ms"],
                "status": "Completed",
                "notes": f"predictions={args.predictions}",
            }
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
