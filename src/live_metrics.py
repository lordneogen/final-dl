# Persist live stage measurements for the monitoring exporter.
"""Local, append-only training telemetry. No external service or dependency."""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path

from src.experiment_context import run_root, current_id

ROOT = run_root()
METRICS_DIR = ROOT / "logs" / "live"


class LiveRun:
    def __init__(self, kind, method, rank=None, seed=None, name=None, directory=None):
        self.directory = Path(directory or METRICS_DIR)
        self.id = f"{name or method}-{uuid.uuid4().hex[:10]}"
        self.started = time.time()
        self.labels = {
            "experiment": current_id(), "kind": str(kind), "method": str(method), "rank": str(rank or 0),
            "seed": str(seed if seed is not None else 0), "run": self.id,
        }
        self.metrics = {}
        self.record(status=1)

    def record(self, **values):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            numeric = {k: float(v) for k, v in values.items()
                       if isinstance(v, (int, float)) and math.isfinite(v)}
            self.metrics.update(numeric)
            now = time.time()
            self.metrics["elapsed_seconds"] = now - self.started
            payload = {"labels": self.labels, "timestamp": now, "metrics": self.metrics}
            with (self.directory / f"{self.id}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": now, **numeric}) + "\n")
            target = self.directory / f"{self.id}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            # Monitoring must not terminate training.
            pass

    def finish(self, success=True):
        self.record(status=2 if success else -1)
