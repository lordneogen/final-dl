# Estimate paired confidence intervals by resampling complaint-level scores.
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean, pstdev
from typing import Any


@dataclass(frozen=True)
class PairedBootstrapResult:
    resamples: int
    seed: int
    confidence: float
    items: int
    mean_a: float
    mean_b: float
    mean_difference: float
    ci_low: float
    ci_high: float
    includes_zero: bool
    difference_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


# Resample matched complaint-level scores to estimate the difference and confidence interval.
def paired_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    resamples: int = 10000,
    seed: int = 20261218,
    confidence: float = 0.95,
    difference_name: str = "b_minus_a",
) -> PairedBootstrapResult:
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        raise ValueError("the two prediction sets share no test ids")
    if len(common) != len(scores_a) or len(common) != len(scores_b):
        raise ValueError("paired bootstrap needs the same test ids on both sides")

    differences = [scores_b[item] - scores_a[item] for item in common]
    rng = random.Random(seed)
    count = len(differences)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += differences[rng.randrange(count)]
        means.append(total / count)

    means.sort()
    alpha = (1.0 - confidence) / 2.0
    ci_low = percentile(means, alpha)
    ci_high = percentile(means, 1.0 - alpha)
    mean_difference = fmean(differences)

    return PairedBootstrapResult(
        resamples=resamples,
        seed=seed,
        confidence=confidence,
        items=count,
        mean_a=fmean([scores_a[item] for item in common]),
        mean_b=fmean([scores_b[item] for item in common]),
        mean_difference=mean_difference,
        ci_low=ci_low,
        ci_high=ci_high,
        includes_zero=ci_low <= 0.0 <= ci_high,
        difference_name=difference_name,
    )


def summarise_seeds(per_seed: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    metrics = sorted({name for values in per_seed.values() for name in values})
    summary: dict[str, dict[str, float]] = {}
    for name in metrics:
        values = [float(seeded[name]) for seeded in per_seed.values() if name in seeded]
        if not values:
            continue
        summary[name] = {
            "runs": len(values),
            "mean": round(fmean(values), 6),
            "min": round(min(values), 6),
            "max": round(max(values), 6),
            "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
        }
    return summary
