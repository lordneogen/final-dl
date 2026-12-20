# Compute field-level and strict-match metrics from saved predictions; no model training is performed.
"""Read-only post-hoc evaluation of saved runs; writes separate reports."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

from src.experiment_context import PROJECT_ROOT, current_id, run_root
from src.evaluation.bootstrap import paired_bootstrap

FIELDS = ("product", "problem_type", "customer_request", "language")
SPECIAL = ("<invalid_json>", "<missing>", "<out_of_set>")


# Index saved JSONL rows by unique ID so labels and predictions can be aligned.
def read_index(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["id"])
        if key in rows:
            raise ValueError(f"Duplicate id {key} in {path}")
        rows[key] = row
    if not rows:
        raise ValueError(f"No rows: {path}")
    return rows


def resolve(root, value):
    p = Path(value)
    if p.is_absolute():
        if p.is_relative_to("/workspace"):
            return PROJECT_ROOT / p.relative_to("/workspace")
        return p
    return root / p


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Calculate field-level scores, all-fields matches and confusion-matrix counts using saved predictions.
def measure(labels, predictions, allowed):
    if labels.keys() != predictions.keys():
        raise ValueError(f"IDs differ: missing={len(labels.keys()-predictions.keys())}, "
                         f"extra={len(predictions.keys()-labels.keys())}")
    matrices = Counter()
    items = {}
    invalid = Counter()
    correct = Counter()
    for key, label in labels.items():
        pred = predictions[key]
        parsed = pred.get("parsed")
        values = {}
        for field in FIELDS:
            gold = label[field]
            if gold not in allowed[field]:
                raise ValueError(f"Unknown gold class {field}={gold!r} at {key}")
            value = parsed.get(field) if isinstance(parsed, dict) else None
            if not isinstance(parsed, dict):
                category = SPECIAL[0]
            elif field not in parsed or value is None:
                category = SPECIAL[1]
            elif not isinstance(value, str) or value not in allowed[field]:
                category = SPECIAL[2]
            else:
                category = value
            matrices[field, gold, category] += 1
            invalid[field, category] += int(category in SPECIAL)
            values[field] = int(isinstance(value, str) and value == gold)
            correct[field] += values[field]
        strict = int(all(values.values()))
        items[key] = {
            "field_mean": sum(values.values()) / len(FIELDS),
            "strict": strict,
            "strict_schema": strict * int(bool(pred.get("schema_valid"))),
        }
    n = len(labels)
    bad = {field: {c: invalid[field, c] for c in SPECIAL} for field in FIELDS}
    result = {
        "items": n,
        **{metric: mean(x[metric] for x in items.values())
           for metric in ("field_mean", "strict", "strict_schema")},
        "valid_json": mean(bool(p.get("valid_json", p.get("parsed") is not None
                                        and p.get("schema_valid"))) for p in predictions.values()),
        "schema_valid": mean(bool(p.get("schema_valid")) for p in predictions.values()),
        "field_accuracy": {f: correct[f] / n for f in FIELDS},
        "invalid_counts": bad,
        "out_of_set_rate": sum(bad[f][SPECIAL[2]] for f in FIELDS) / (n * len(FIELDS)),
        "out_of_set_items": sum(
            isinstance(p.get("parsed"), dict) and any(
                f in p["parsed"] and p["parsed"][f] is not None
                and (not isinstance(p["parsed"][f], str) or p["parsed"][f] not in allowed[f])
                for f in FIELDS)
            for p in predictions.values()),
    }
    return result, items, matrices


def group_name(result):
    method = str(result["method"])
    if method == "prompting":
        return method
    if method not in ("lora", "qlora") or result.get("rank") is None:
        raise ValueError(f"Unsupported method/rank: {method}/{result.get('rank')}")
    return f"{method}-r{int(result['rank'])}"


def summarize(runs):
    keys = ("field_mean", "strict", "strict_schema", "valid_json", "schema_valid",
            "out_of_set_rate")
    return {k: {"mean": mean(r[k] for r in runs),
                "std_population": pstdev(r[k] for r in runs) if len(runs) > 1 else None}
            for k in keys}


def write_matrix(path, field, counts, allowed):
    classes = list(allowed[field])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gold / predicted", *classes, *SPECIAL])
        for gold in classes:
            writer.writerow([gold, *(counts[field, gold, p] for p in classes + list(SPECIAL))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default=current_id())
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    root = run_root(args.id)
    os.environ["DL_EXPERIMENT_ID"] = args.id
    from src.config import taxonomy, load
    tax = taxonomy()
    if set(tax.scored_fields) != set(FIELDS):
        raise ValueError("Unexpected scored fields; review metric definitions first")
    allowed = {f: tax.allowed(f) for f in FIELDS}
    if any(set(a) & set(SPECIAL) for a in allowed.values()):
        raise ValueError("Taxonomy overlaps with reserved matrix categories")
    inputs = load("pipeline")["input_files"]
    label_path = resolve(root, inputs["test_labels" if args.split == "test" else "validation"])
    labels = read_index(label_path)
    runs, item_scores, matrices = defaultdict(list), {}, defaultdict(Counter)
    skipped = []
    for path in sorted((root / "experiments/results").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("split") != args.split:
            continue
        if not meta.get("labels") or resolve(root, meta["labels"]).resolve() != label_path.resolve():
            skipped.append(path.name)
            continue
        group = group_name(meta)
        seed = int(meta["seed"])
        key = (group, seed)
        if key in item_scores:
            raise ValueError(f"Duplicate result for {key}; keep one canonical result")
        pred_path = resolve(root, meta["predictions"])
        preds = read_index(pred_path)
        metrics, items, counts = measure(labels, preds, allowed)
        expected = meta.get("exact_match_accuracy")
        matches = None if expected is None else abs(metrics["field_mean"] - float(expected)) < 1e-6
        if matches is False:
            print(f"WARNING: stored field average differs: {path.name}")
        runs[group].append({"seed": seed, "run_id": meta["run_id"],
                            "predictions": str(pred_path.relative_to(root)) if pred_path.is_relative_to(root) else str(pred_path),
                            "predictions_sha256": sha(pred_path),
                            "matches_stored_field_mean": matches,
                            "latency": meta.get("latency", {}),
                            **metrics})
        item_scores[key] = items
        matrices[group].update(counts)
    if not runs:
        raise ValueError(f"No canonical {args.split} results for {args.id}")
    groups = {g: {"seeds": sorted(r["seed"] for r in rs), "summary": summarize(rs), "runs": rs}
              for g, rs in sorted(runs.items())}
    comparisons = []
    for a in sorted(g for g in groups if g.startswith("lora-r")):
        b = a.replace("lora-", "qlora-", 1)
        if b not in groups:
            continue
        seeds = sorted(set(groups[a]["seeds"]) & set(groups[b]["seeds"]))
        if not seeds:
            continue
        for metric in ("field_mean", "strict"):
            scores = lambda group: {
                key: mean(item_scores[group, s][key][metric] for s in seeds) for key in labels}
            ci = paired_bootstrap(scores(a), scores(b), resamples=10000,
                                  seed=20261218, difference_name="qlora_minus_lora").to_dict()
            comparisons.append({"a": a, "b": b, "metric": metric, "seeds": seeds, **ci})
    out = root / "reports/extra_metrics" / args.split
    out.mkdir(parents=True, exist_ok=True)
    report = {"experiment": args.id, "split": args.split, "items": len(labels),
              "labels_sha256": sha(label_path), "skipped_noncanonical_results": skipped,
              "groups": groups, "paired_bootstrap": comparisons}
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Extra metrics — {args.id} / {args.split}", f"Items: {len(labels)}",
             "", "All metrics in %. Mean ± population SD across observed seeds; — means only one seed.",
             "Field mean is the existing project's average of four field scores.",
             "Strict requires all four classification fields correct; Strict+schema also requires schema_valid.",
             "Out-of-set excludes absent/null fields and unparsed JSON (separate bins in CSV).",
             "", "| Method | Seeds | Field mean | Strict 4/4 | Strict+schema | Valid JSON | Schema valid | Out-of-set fields |",
             "|---|---|---|---|---|---|---|---|"]
    for group, data in groups.items():
        def fmt(k):
            m = data["summary"][k]
            sd = m["std_population"]
            return f"{100*m['mean']:.2f} ± " + ("—" if sd is None else f"{100*sd:.2f}")
        lines.append("| " + " | ".join([group, ", ".join(map(str, data["seeds"])),
                     *(fmt(k) for k in ("field_mean","strict","strict_schema","valid_json","schema_valid","out_of_set_rate"))]) + " |")
        for field in FIELDS:
            write_matrix(out / f"confusion_{group}_{field}.csv", field, matrices[group], allowed)
    lines += ["", "Confusion matrices: rows = true classes; columns = predicted classes. Counts pooled over seeds.",
              "", "## Paired bootstrap (QLoRA − LoRA, percentage points)",
              "Matched seeds averaged per item, then paired item bootstrap (10,000 draws, 95% CI). "
              "The interval does not estimate uncertainty over training seeds.", "",
              "| Comparison | Metric | Matched seeds | Difference | 95% CI | Includes zero |",
              "|---|---|---|---|---|---|"]
    for c in comparisons:
        lines.append(f"| {c['b']} − {c['a']} | {c['metric']} | {c['seeds']} | "
                     f"{100*c['mean_difference']:+.2f} | [{100*c['ci_low']:+.2f}, {100*c['ci_high']:+.2f}] | {c['includes_zero']} |")
    lines += ["", "## Recorded latency (not a new benchmark)", "",
              "| Method | Seed | Batch sizes | Mean ms | p95 ms | Amortized mean ms |",
              "|---|---|---|---|---|---|"]
    for group, data in groups.items():
        for r in data["runs"]:
            lat = r["latency"]
            lines.append(f"| {group} | {r['seed']} | {lat.get('actual_batch_sizes', lat.get('batch_size','n/a'))} | "
                         f"{lat.get('mean_ms','n/a')} | {lat.get('p95_ms','n/a')} | {lat.get('amortized_mean_ms','n/a')} |")
    lines += ["", "Latency is recorded batch response time, not single-request latency. "
              "A fair hardware benchmark needs equal settings and a new timed run.",
              "Peak memory remains in the existing experiment reports; no new GPU measurement is performed.",
              f"Skipped noncanonical results: {', '.join(skipped) or 'none'}."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "summary.md")


if __name__ == "__main__":
    main()
