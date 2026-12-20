# Append experiment metadata and measurements to the project CSV log.
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import config_value, paths
from src.log import get_logger

log = get_logger("experiment_log")

COLUMNS = [
    "run_id",
    "timestamp",
    "method",
    "rank",
    "seed",
    "epochs",
    "train_loss",
    "val_loss",
    "val_exact_match",
    "test_exact_match",
    "valid_json_rate",
    "trainable_parameters",
    "total_parameters",
    "trainable_percent",
    "peak_train_memory_mb",
    "peak_inference_memory_mb",
    "training_time_s",
    "mean_latency_ms",
    "p95_latency_ms",
    "status",
    "error",
    "config_hash",
    "notes",
]


def log_path() -> Path:
    configured = config_value("experiment_log")
    return paths().root / configured


def append_run(run: dict[str, Any], *, path: Path | None = None) -> Path:
    target = path or log_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    row = {column: run.get(column, "") for column in COLUMNS}
    unknown = sorted(set(run) - set(COLUMNS))
    if unknown:
        raise ValueError(f"unknown experiment log fields: {unknown}")

    row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc).isoformat(timespec="seconds")

    import fcntl
    with target.open("a", encoding="utf-8", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            if target.stat().st_size == 0:
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    log.info(
        "experiment logged run_id=%s method=%s rank=%s seed=%s status=%s",
        row["run_id"],
        row["method"],
        row["rank"],
        row["seed"],
        row["status"],
    )
    return target
