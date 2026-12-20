# Aggregate recorded generation times into latency summary statistics.
from __future__ import annotations

from collections.abc import Iterable
from statistics import fmean
from typing import Any

from src.evaluation.bootstrap import percentile


def latency_stats(latencies_ms: Iterable[float], *, batch_size: int = 1) -> dict[str, Any]:
    values = sorted(latencies_ms)
    if not values:
        raise ValueError("no latency samples measured")

    return {
        "samples": len(values),
        "batch_size": batch_size,
        "mean_ms": round(fmean(values), 3),
        "median_ms": round(percentile(values, 0.5), 3),
        "p95_ms": round(percentile(values, 0.95), 3),
        "min_ms": round(values[0], 3),
        "max_ms": round(values[-1], 3),
    }


def latencies_from_predictions(records: Iterable[dict]) -> list[float]:
    values: list[float] = []
    for record in records:
        value = record.get("latency_ms")
        if isinstance(value, (int, float)):
            values.append(float(value))
    if not values:
        raise ValueError("prediction records carry no latency_ms values")
    return values
