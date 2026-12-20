# Validate complaint fields, taxonomy membership and source provenance.
from __future__ import annotations

from typing import Any

from src.config import Taxonomy, taxonomy
from src.data.normalize import normalize_label

TEXT_MIN_LENGTH = 8
TEXT_MAX_LENGTH = 1000


class ValidationError(ValueError):
    pass


def validate_complaint(
    record: dict[str, Any],
    *,
    split: str,
    tax: Taxonomy | None = None,
) -> list[str]:
    tax = tax or taxonomy()
    problems: list[str] = []

    for field in ("id", "text", "reply"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{field}: expected a non-empty string")

    for field in ("product", "problem_type", "customer_request", "language"):
        value = record.get(field)
        if not isinstance(value, str):
            problems.append(f"{field}: expected a string")
            continue
        allowed = tax.allowed(field)
        if normalize_label(value) != value or value not in allowed:
            problems.append(f"{field}: {value!r} is outside {allowed}")

    raw_text = record.get("text")
    if isinstance(raw_text, str):
        if len(raw_text) < TEXT_MIN_LENGTH:
            problems.append(f"text: shorter than {TEXT_MIN_LENGTH} characters")
        if len(raw_text) > TEXT_MAX_LENGTH:
            problems.append(f"text: longer than {TEXT_MAX_LENGTH} characters")

    problems.extend(_validate_provenance(record, split))

    reply = record.get("reply")
    if isinstance(reply, str) and not reply.strip():
        problems.append("reply: blank")

    return [f"id={record.get('id')}: {problem}" for problem in problems]


def _validate_provenance(record: dict[str, Any], split: str) -> list[str]:
    problems: list[str] = []
    synthetic = record.get("is_synthetic")
    if not isinstance(synthetic, bool):
        problems.append("is_synthetic: expected a boolean")

    source = record.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("kind"), str):
        problems.append("source.kind: expected a string describing where the complaint came from")

    if split == "test":
        if synthetic is True:
            problems.append("test: synthetic examples are not allowed")
        if isinstance(source, dict) and not source.get("reference"):
            problems.append("test: source.reference (url or collection note) is required")

    if split in {"train", "validation"} and isinstance(source, dict):
        group = source.get("group")
        if not isinstance(group, str) or not group:
            problems.append("source.group: required so one author or source stays in one split")

    return problems


def assert_dataset(records: list[dict[str, Any]], *, split: str, tax: Taxonomy | None = None) -> None:
    tax = tax or taxonomy()
    errors: list[str] = []
    seen_ids: set[str] = set()

    for record in records:
        errors.extend(validate_complaint(record, split=split, tax=tax))
        record_id = record.get("id")
        if record_id in seen_ids:
            errors.append(f"id={record_id}: duplicate id")
        seen_ids.add(record_id)

    if errors:
        preview = "\n".join(errors[:20])
        raise ValidationError(f"{split}: {len(errors)} validation problems\n{preview}")
