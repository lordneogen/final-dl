# Build labeling worksheets from candidate reviews and apply reviewed corrections.
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import load, taxonomy
from src.data.language import (
    guess_language,
    has_kazakh_letters,
    kazakh_marker_count,
    russian_marker_count,
)
from src.data.normalize import normalize_text, read_jsonl, tokenize, write_jsonl
from src.data.schema import assert_dataset
from src.log import get_logger

log = get_logger("worksheet")


def hints() -> dict[str, dict[str, list[str]]]:
    raw = load("annotation_hints")
    return {field: {label: [str(item).casefold() for item in values] for label, values in labels.items()} for field, labels in raw.items()}


def hint_labels(text: str, field: str, lexicons: dict[str, dict[str, list[str]]]) -> list[str]:
    lowered = text.casefold()
    scored = []
    for label, needles in lexicons.get(field, {}).items():
        hits = sum(1 for needle in needles if needle in lowered)
        if hits:
            scored.append((hits, label))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [label for _, label in scored]


def likely_mixed(text: str, tax=None) -> bool:
    tax = tax or taxonomy()
    kazakh_signal = has_kazakh_letters(text, tax) or kazakh_marker_count(text, tax) >= tax.kazakh_marker_min
    return kazakh_signal and russian_marker_count(text, tax) >= 1


def build_worksheet(
    raw_records: list[dict[str, Any]],
    *,
    language: str | None = None,
    min_tokens: int = 5,
    ratings: tuple[int, ...] | None = (1, 2, 3),
    limit: int | None = None,
    loose_mixed: bool = False,
) -> list[dict[str, Any]]:
    lexicons = hints()
    rows: list[dict[str, Any]] = []

    for record in raw_records:
        text = normalize_text(str(record.get("text", "")))
        tokens = tokenize(text)
        if len(tokens) < min_tokens:
            continue
        rating = record.get("rating")
        if ratings and (not isinstance(rating, int) or rating not in ratings):
            continue
        guess = guess_language(text)
        if language == "mixed" and loose_mixed:
            if not likely_mixed(text):
                continue
        elif language and guess.language != language:
            continue
        rows.append(
            {
                "text": text,
                "source": {
                    "kind": record.get("source_kind"),
                    "group": record.get("group"),
                    "reference": record.get("reference"),
                },
                "external_id": record.get("external_id"),
                "published": record.get("published"),
                "rating": rating,
                "language_rule": guess.language,
                "rule_reason": guess.reason,
                "needs_review": guess.needs_review,
                "hint_product": hint_labels(text, "product", lexicons),
                "hint_problem_type": hint_labels(text, "problem_type", lexicons),
                "hint_customer_request": hint_labels(text, "customer_request", lexicons),
            }
        )

    rows.sort(key=lambda row: (str(row.get("published") or ""), str(row.get("external_id") or "")), reverse=True)
    if limit:
        rows = rows[:limit]
    for index, row in enumerate(rows, start=1):
        row["worksheet_id"] = f"ws_{index:04d}"

    log.info(
        "worksheet built: %s rows (language=%s min_tokens=%s ratings=%s)",
        len(rows),
        language,
        min_tokens,
        ratings,
    )
    return rows


def apply_corrections(worksheet: list[dict[str, Any]], corrections: list[dict[str, Any]], *, prefix: str = "test") -> list[dict[str, Any]]:
    by_id = {str(row["worksheet_id"]): row for row in worksheet}
    known_ids = set(by_id)
    tax = taxonomy()

    missing = sorted({str(item.get("worksheet_id")) for item in corrections} - known_ids)
    if missing:
        raise ValueError(f"corrections reference unknown worksheet ids: {missing[:10]}")

    labeled: list[dict[str, Any]] = []
    for index, correction in enumerate(corrections, start=1):
        row = by_id[str(correction["worksheet_id"])]
        for field in ("product", "problem_type", "customer_request", "language", "reply"):
            if field not in correction:
                raise ValueError(f"{correction['worksheet_id']}: field {field} was not labeled")

        language = correction["language"]
        if language not in tax.languages:
            raise ValueError(f"{correction['worksheet_id']}: language {language} is not allowed")
        if correction["reply"].strip() == "":
            raise ValueError(f"{correction['worksheet_id']}: reply must not be empty")

        labeled.append(
            {
                "id": f"{prefix}_{index:03d}",
                "text": row["text"],
                "product": correction["product"],
                "problem_type": correction["problem_type"],
                "customer_request": correction["customer_request"],
                "language": language,
                "reply": correction["reply"].strip(),
                "is_synthetic": False,
                "source": {**row["source"], "external_id": row.get("external_id"), "published": row.get("published")},
            }
        )

    assert_dataset(labeled, split="test")
    log.info("applied %s corrections -> %s labeled records", len(corrections), len(labeled))
    return labeled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or apply the manual labeling worksheet")
    parser.add_argument("--from", dest="source", nargs="+", help="raw candidate jsonl files")
    parser.add_argument("--corrections", help="jsonl of human labels keyed by worksheet_id")
    parser.add_argument("--worksheet", help="worksheet jsonl to apply corrections against")
    parser.add_argument("--language", choices=["kk", "ru", "mixed"])
    parser.add_argument(
        "--loose-mixed",
        action="store_true",
        help="list code-switched candidates with a single Russian marker, not only rule-confirmed mixed",
    )
    parser.add_argument("--min-tokens", type=int, default=5)
    parser.add_argument("--ratings", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prefix", default="test")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.source:
        records: list[dict[str, Any]] = []
        for path in args.source:
            before = len(records)
            records.extend(read_jsonl(Path(path)))
            log.info("read %s records from %s", len(records) - before, path)
        rows = build_worksheet(
            records,
            language=args.language,
            min_tokens=args.min_tokens,
            ratings=tuple(args.ratings) if args.ratings else None,
            limit=args.limit,
            loose_mixed=args.loose_mixed,
        )
        count = write_jsonl(Path(args.out), rows)
        print(json.dumps({"worksheet": args.out, "rows": count}, ensure_ascii=False))
        return 0

    if args.corrections and args.worksheet:
        labeled = apply_corrections(
            read_jsonl(Path(args.worksheet)),
            read_jsonl(Path(args.corrections)),
            prefix=args.prefix,
        )
        count = write_jsonl(Path(args.out), labeled)
        print(json.dumps({"labeled": args.out, "records": count}, ensure_ascii=False))
        return 0

    parser.error("pass --from to build a worksheet, or --corrections with --worksheet to apply labels")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
