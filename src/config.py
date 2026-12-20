# Load experiment-scoped YAML settings and expose the active taxonomy and file paths.
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.experiment_context import run_root

REPO_ROOT = run_root()
CONFIG_DIR = REPO_ROOT / "configs"


def load(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must contain a mapping")
    return data


def config_value(key: str, *, config_name: str = "evaluation") -> Any:
    data = load(config_name)
    if key not in data:
        raise KeyError(f"{config_name}.yaml has no key {key!r}")
    return data[key]


@dataclass(frozen=True)
class Taxonomy:
    products: tuple[str, ...]
    problem_types: tuple[str, ...]
    customer_requests: tuple[str, ...]
    languages: tuple[str, ...]
    required_fields: tuple[str, ...]
    scored_fields: tuple[str, ...]
    kazakh_letters: str
    latin_kazakh_letters: str
    kazakh_marker_min: int
    kazakh_markers: frozenset[str]
    russian_marker_min: int
    russian_markers: frozenset[str]

    def allowed(self, field_name: str) -> tuple[str, ...]:
        mapping = {
            "product": self.products,
            "problem_type": self.problem_types,
            "customer_request": self.customer_requests,
            "language": self.languages,
        }
        if field_name not in mapping:
            raise KeyError(f"field {field_name} has no closed value set")
        return mapping[field_name]


@dataclass(frozen=True)
class Paths:
    root: Path
    raw_train: Path
    raw_validation: Path
    processed: Path
    test: Path
    predictions: Path
    experiments: Path
    reports: Path

    def resolve(self, relative: str) -> Path:
        return self.root / relative


@lru_cache(maxsize=1)
def taxonomy() -> Taxonomy:
    raw = load("taxonomy")
    rule = raw["language_rule"]
    return Taxonomy(
        products=tuple(raw["products"]),
        problem_types=tuple(raw["problem_types"]),
        customer_requests=tuple(raw["customer_requests"]),
        languages=tuple(raw["languages"]),
        required_fields=tuple(raw["required_fields"]),
        scored_fields=tuple(raw["scored_fields"]),
        kazakh_letters=rule["kazakh_letters"],
        latin_kazakh_letters=rule["latin_kazakh_letters"],
        kazakh_marker_min=int(rule["kazakh_marker_min"]),
        kazakh_markers=frozenset(rule["kazakh_markers"]),
        russian_marker_min=int(rule["russian_marker_min"]),
        russian_markers=frozenset(rule["russian_markers"]),
    )


@lru_cache(maxsize=1)
def paths() -> Paths:
    return Paths(
        root=REPO_ROOT,
        raw_train=REPO_ROOT / "data" / "raw" / "train",
        raw_validation=REPO_ROOT / "data" / "raw" / "validation",
        processed=REPO_ROOT / "data" / "processed",
        test=REPO_ROOT / "data" / "test",
        predictions=REPO_ROOT / "predictions",
        experiments=REPO_ROOT / "experiments",
        reports=REPO_ROOT / "reports",
    )
