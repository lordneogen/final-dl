# Classify prediction errors and export examples for manual inspection.
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.config import taxonomy
from src.data.normalize import read_jsonl
from src.log import get_logger

log = get_logger("error_analysis")

FIELD_TO_CATEGORY = {
    "product": "product_classification_error",
    "problem_type": "problem_classification_error",
    "customer_request": "customer_request_extraction_error",
    "language": "language_detection_error",
}

CATEGORIES = [
    "language_detection_error",
    "product_classification_error",
    "problem_classification_error",
    "customer_request_extraction_error",
    "invalid_json",
    "hallucinated_information",
    "incorrect_or_irrelevant_reply",
    "mixed_language_understanding_failure",
]


def classify_prediction(
    prediction: dict[str, Any],
    label: dict[str, Any],
    *,
    hallucinated: bool = False,
    reply_rejected: bool = False,
) -> list[str]:
    parsed = prediction.get("parsed")
    causes: list[str] = []

    if parsed is None or not prediction.get("schema_valid"):
        causes.append("invalid_json")

    if parsed is not None:
        for field, category in FIELD_TO_CATEGORY.items():
            predicted = parsed.get(field)
            if isinstance(predicted, str) and predicted != label.get(field):
                causes.append(category)

        if label.get("language") == "mixed" and isinstance(parsed.get("language"), str):
            if parsed["language"] in {"kk", "ru"} and parsed["language"] != label.get("language"):
                causes.append("mixed_language_understanding_failure")

    if hallucinated:
        causes.append("hallucinated_information")
    if reply_rejected:
        causes.append("incorrect_or_irrelevant_reply")

    return sorted(set(causes), key=CATEGORIES.index)


def build_table(
    predictions: Sequence[dict],
    labels: Sequence[dict],
    *,
    method: str,
    annotations: Sequence[dict] | None = None,
) -> list[dict[str, Any]]:
    by_id = {str(label["id"]): label for label in labels}
    annotated = {str(row["id"]): row for row in (annotations or [])}
    rows: list[dict[str, Any]] = []

    for prediction in predictions:
        prediction_id = str(prediction.get("id"))
        label = by_id.get(prediction_id)
        if label is None:
            raise ValueError(f"prediction id {prediction_id} has no label")

        annotation = annotated.get(prediction_id, {})
        causes = classify_prediction(
            prediction,
            label,
            hallucinated=bool(annotation.get("hallucination")),
            reply_rejected=bool(annotation.get("reply_rejected")),
        )
        parsed = prediction.get("parsed") or {}
        rows.append(
            {
                "complaint_id": prediction_id,
                "language": label.get("language"),
                "method": method,
                "expected": json.dumps(
                    {name: label.get(name) for name in taxonomy().scored_fields}, ensure_ascii=False
                ),
                "predicted": json.dumps(
                    {name: parsed.get(name) for name in taxonomy().scored_fields}, ensure_ascii=False
                ),
                "causes": ";".join(causes),
                "text": label.get("text", ""),
            }
        )

    return rows


def write_csv(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["complaint_id", "language", "method", "expected", "predicted", "causes", "text"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the error analysis table from saved predictions")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--annotations", help="optional manual hallucination/reply annotation jsonl")
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    rows = build_table(
        read_jsonl(Path(args.predictions)),
        read_jsonl(Path(args.labels)),
        method=args.method,
        annotations=read_jsonl(Path(args.annotations)) if args.annotations else None,
    )
    write_csv(rows, Path(args.out))

    counter = Counter(cause for row in rows for cause in row["causes"].split(";") if cause)
    log.info("error table: %s rows -> %s", len(rows), args.out)
    log.info("cause counts: %s", json.dumps(dict(counter), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
