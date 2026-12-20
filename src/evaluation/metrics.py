# Score each categorical field and aggregate predictions by language and field.
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.config import Taxonomy, taxonomy


@dataclass
class ItemScore:
    id: str
    language: str
    valid_json: bool
    schema_valid: bool
    field_scores: dict[str, float] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        scores = self.field_scores
        return sum(scores.values()) / len(scores) if scores else 0.0


# Score parsed fields individually; an absent parsed object receives the configured zero/fallback score.
def score_prediction(
    prediction: dict[str, Any],
    label: dict[str, Any],
    *,
    tax: Taxonomy | None = None,
    invalid_json_field_score: float = 0.0,
) -> ItemScore:
    tax = tax or taxonomy()
    schema_valid = bool(prediction.get("schema_valid"))
    parsed = prediction.get("parsed")
    valid_json = bool(prediction.get("valid_json", parsed is not None and schema_valid))

    item = ItemScore(
        id=str(label.get("id")),
        language=str(label.get("language")),
        valid_json=valid_json,
        schema_valid=schema_valid,
    )

    if parsed is None:
        item.field_scores = {name: float(invalid_json_field_score) for name in tax.scored_fields}
        return item

    for name in tax.scored_fields:
        predicted = parsed.get(name)
        item.field_scores[name] = int(isinstance(predicted, str) and predicted == label.get(name))

    return item


# Join predictions with their reference rows by ID, rejecting incomplete joins.
def score_items(
    predictions: Iterable[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
    *,
    tax: Taxonomy | None = None,
) -> list[ItemScore]:
    tax = tax or taxonomy()
    by_id = {str(label["id"]): label for label in labels}
    items: list[ItemScore] = []
    missing: list[str] = []

    for prediction in predictions:
        prediction_id = str(prediction.get("id"))
        label = by_id.get(prediction_id)
        if label is None:
            missing.append(prediction_id)
            continue
        items.append(score_prediction(prediction, label, tax=tax))

    predicted_ids = {str(prediction.get("id")) for prediction in predictions}
    unaccounted = sorted(set(by_id) - predicted_ids)
    if missing:
        raise ValueError(f"predictions reference unknown ids: {missing[:10]}")
    if unaccounted:
        raise ValueError(f"predictions are missing {len(unaccounted)} test ids, e.g. {unaccounted[:10]}")

    return items


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# Aggregate classification correctness and format validity overall, per field and per language.
def aggregate(items: Sequence[ItemScore], *, tax: Taxonomy | None = None) -> dict[str, Any]:
    tax = tax or taxonomy()
    if not items:
        raise ValueError("no scored predictions to aggregate")

    result: dict[str, Any] = {
        "count": len(items),
        "exact_match_accuracy": round(mean([item.mean for item in items]), 6),
        "valid_json_rate": round(mean([float(item.valid_json) for item in items]), 6),
        "schema_valid_rate": round(mean([float(item.schema_valid) for item in items]), 6),
        "field_accuracy": {
            name: round(mean([float(item.field_scores.get(name, 0)) for item in items]), 6)
            for name in tax.scored_fields
        },
        "by_language": {},
    }

    for language in tax.languages:
        subset = [item for item in items if item.language == language]
        if not subset:
            continue
        result["by_language"][language] = {
            "count": len(subset),
            "exact_match_accuracy": round(mean([item.mean for item in subset]), 6),
            "valid_json_rate": round(mean([float(item.valid_json) for item in subset]), 6),
            "field_accuracy": {
                name: round(mean([float(item.field_scores.get(name, 0)) for item in subset]), 6)
                for name in tax.scored_fields
            },
        }

    return result


def per_item_scores(items: Sequence[ItemScore]) -> dict[str, float]:
    return {item.id: item.mean for item in items}
