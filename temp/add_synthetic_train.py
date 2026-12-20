from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml
from src.data.raw_pipeline import remove_near
from src.data.normalize import dedup_key

def read(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def write(path: Path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description="Create a fresh experiment with synthetic TRAIN-only augmentation")
    parser.add_argument("--base", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    for eid in (args.base, args.id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", eid) or eid == "legacy":
            parser.error("Invalid experiment ID")
    project = Path.cwd()
    runs = project / "runs"
    base, target = runs / args.base, runs / args.id
    if target.exists():
        raise SystemExit(f"{target} already exists. Choose a fresh --id.")
    metadata = json.loads((base / "experiment.json").read_text(encoding="utf-8"))
    if metadata.get("smoke"):
        raise SystemExit("Use a full, non-smoke base experiment.")
    processed = base / "data/processed"
    train = read(processed / "train.jsonl")
    val = read(processed / "validation.jsonl")
    holdout = read(processed / "holdout.jsonl") if (processed / "holdout.jsonl").exists() else []
    if not train or not val or any(r.get("is_synthetic") for r in val + holdout):
        raise SystemExit("Expected nonempty train/validation and real-only evaluation data.")
    synthetic = read(args.input)
    if len(synthetic) != 500 or any(r.get("is_synthetic") is not True or r.get("source", {}).get("kind") != "synthetic_generated" for r in synthetic):
        raise SystemExit("Expected exactly 500 explicitly synthetic records.")
    tax = yaml.safe_load((base / "configs/taxonomy.yaml").read_text(encoding="utf-8"))
    field_map = {"product":"products", "problem_type":"problem_types", "customer_request":"customer_requests", "language":"languages"}
    for row in synthetic:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("id", "text", "reply")):
            raise SystemExit("Invalid synthetic row.")
        if not 8 <= len(row["text"]) <= 1000:
            raise SystemExit("Synthetic text length is invalid.")
        if any(row.get(k) not in tax[v] for k, v in field_map.items()):
            raise SystemExit("Base experiment taxonomy differs from expanded taxonomy.")
    reference = train + val + holdout
    test_file = base / "data/test/complaints.jsonl"
    if test_file.is_file():
        reference += read(test_file)
    ref_ids = {r["id"] for r in reference}
    syn_ids = {r["id"] for r in synthetic}
    if len(syn_ids) != 500 or ref_ids & syn_ids:
        raise SystemExit("Duplicate record IDs.")
    keys = {dedup_key(r["text"]) for r in reference}
    syn_keys = {dedup_key(r["text"]) for r in synthetic}
    if len(syn_keys) != 500 or keys & syn_keys:
        raise SystemExit("Exact text duplicates detected. No experiment created.")
    groups = {r.get("source", {}).get("group") for r in reference}
    if groups & {r["source"]["group"] for r in synthetic}:
        raise SystemExit("Source group collision.")
    print("Checking near duplicates against existing datasets...", flush=True)
    retained = {r["id"] for r in remove_near(reference + synthetic)}
    if not syn_ids <= retained:
        raise SystemExit("Near duplicate synthetic record detected. No experiment created.")
    now = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix=".augment-", dir=runs) as temp:
        staging = Path(temp) / "experiment"
        staging.mkdir()
        for sub in ("configs", "data"):
            shutil.copytree(base / sub, staging / sub)
        for sub in ("logs", "models/lora", "models/qlora", "predictions", "experiments/results", "reports/figures"):
            (staging / sub).mkdir(parents=True)
        notes = base / "reports/report_notes.md"
        if notes.is_file():
            shutil.copy2(notes, staging / "reports/report_notes.md")
        dest = staging / "data/processed"
        for old in ("smoke_train.jsonl", "smoke_validation.jsonl"):
            (dest / old).unlink(missing_ok=True)
        write(dest / "synthetic_train_500.jsonl", synthetic)
        write(dest / "train.jsonl", train + synthetic)
        assert sha(dest / "validation.jsonl") == sha(processed / "validation.jsonl")
        if holdout:
            assert sha(dest / "holdout.jsonl") == sha(processed / "holdout.jsonl")
        info = {"base_experiment": args.base, "synthetic_count": 500, "real_train_count": sum(not r.get("is_synthetic") for r in train), "base_train_count": len(train), "train_only": True, "input_sha256": sha(args.input)}
        manifest_path = dest / "split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest.setdefault("counts", {})["train"] = len(train) + 500
        manifest.setdefault("groups", {})["train"] = sorted({r["source"]["group"] for r in train + synthetic})
        manifest.setdefault("sha256", {})["train"] = sha(dest / "train.jsonl")
        manifest["synthetic_augmentation"] = info
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        new_metadata = {k: metadata[k] for k in ("batch_size", "cpu_workers", "label_mode", "label_model", "review_mode") if k in metadata}
        new_metadata.update(experiment_id=args.id, status="created", created_at=now, updated_at=now, smoke=False,
                            label_reviewed=False, train_sha=sha(dest / "train.jsonl"), validation_sha=sha(dest / "validation.jsonl"), synthetic_augmentation=info)
        (staging / "experiment.json").write_text(json.dumps(new_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(target)
    print(f"Created {target}: train {len(train)} + 500 = {len(train)+500}, validation {len(val)}, holdout {len(holdout)} unchanged.")
    print(f"Run: python3 -m scripts.experimentctl resume {args.id}")

if __name__ == "__main__":
    main()
