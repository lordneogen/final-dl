# Resolve experiment IDs, directories, metadata and isolated run snapshots.
"""Experiment directory isolation and immutable input snapshots; standard library only."""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Experiment ID must be 1–64 letters, digits, hyphens or underscores")
    return value


def current_id():
    return validate_id(os.getenv("DL_EXPERIMENT_ID", "legacy") or "legacy")


def run_root(experiment_id=None, project=PROJECT_ROOT):
    experiment_id = validate_id(experiment_id or current_id())
    return project if experiment_id == "legacy" else project / "runs" / experiment_id


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_metadata(root):
    path = root / "experiment.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def update_metadata(root, **values):
    old = read_metadata(root)
    old.update(values, updated_at=datetime.now(timezone.utc).isoformat())
    atomic_json(root / "experiment.json", old)


def create_experiment(experiment_id, *, project=PROJECT_ROOT, batch_size=32, cpu_workers=3):
    experiment_id = validate_id(experiment_id)
    if experiment_id == "legacy":
        raise ValueError("legacy is reserved for the original project")
    root = run_root(experiment_id, project)
    if root.exists():
        raise FileExistsError(f"Experiment {experiment_id} already exists; use resume")
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = root.parent / (".creating-" + uuid.uuid4().hex)
    try:
        tmp.mkdir()
        shutil.copytree(project / "configs", tmp / "configs")
        shutil.copytree(project / "data", tmp / "data")
        for rel in ("logs", "models/lora", "models/qlora", "predictions", "experiments/results", "reports/figures"):
            (tmp / rel).mkdir(parents=True, exist_ok=True)
        notes = project / "reports/report_notes.md"
        if notes.is_file():
            shutil.copy2(notes, tmp / "reports/report_notes.md")
        update_metadata(tmp, experiment_id=experiment_id, status="created",
                        batch_size=int(batch_size), cpu_workers=int(cpu_workers),
                        created_at=datetime.now(timezone.utc).isoformat())
        os.rename(tmp, root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return root


def list_experiments(project=PROJECT_ROOT):
    roots = [("legacy", project)]
    if (project / "runs").is_dir():
        roots += [(p.name, p) for p in sorted((project / "runs").iterdir())
                  if p.is_dir() and not p.name.startswith(".") and (p / "experiment.json").is_file()]
    return [{"id": key, **read_metadata(path), "root": str(path)} for key,path in roots]
