# Validate dataset files and compare their text and source-group overlap.
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.config import taxonomy
from src.data.dedupe import find_near_duplicates
from src.data.normalize import read_jsonl
from src.data.schema import ValidationError, assert_dataset
from src.log import get_logger

log = get_logger("validate")


def describe(records: list[dict], *, split: str) -> dict[str, object]:
    tax = taxonomy()
    languages = Counter(str(record.get("language")) for record in records)
    synthetic = Counter(bool(record.get("is_synthetic")) for record in records)
    products = Counter(str(record.get("product")) for record in records)
    problems = Counter(str(record.get("problem_type")) for record in records)
    requests = Counter(str(record.get("customer_request")) for record in records)
    groups = {str(record.get("source", {}).get("group")) for record in records}

    summary: dict[str, object] = {
        "split": split,
        "records": len(records),
        "languages": dict(languages),
        "synthetic": {str(key): value for key, value in synthetic.items()},
        "products": {name: products.get(name, 0) for name in tax.products},
        "problem_types": {name: problems.get(name, 0) for name in tax.problem_types},
        "customer_requests": {name: requests.get(name, 0) for name in tax.customer_requests},
        "source_groups": len(groups),
    }

    field_by_counter = {
        "products": "product",
        "problem_types": "problem_type",
        "customer_requests": "customer_request",
    }
    for name, counter in (("products", products), ("problem_types", problems), ("customer_requests", requests)):
        allowed = set(tax.allowed(field_by_counter[name]))
        unexpected = {key: value for key, value in counter.items() if key not in allowed}
        if unexpected:
            raise ValidationError(f"{split}: {name} contains unexpected values {unexpected}")

    return summary


# Check normalized text, near duplicates and shared source-group metadata across two datasets.
def audit_leakage(left: list[dict], right: list[dict]) -> dict[str, object]:
    from src.data.normalize import dedup_key

    left_keys = {dedup_key(str(record.get("text", ""))) for record in left}
    exact = sum(1 for record in right if dedup_key(str(record.get("text", ""))) in left_keys)

    merged = list(left) + list(right)
    offset = len(left)
    near = [pair for pair in find_near_duplicates(merged) if pair.left < offset <= pair.right]

    shared_groups = {
        str(record.get("source", {}).get("group")) for record in left
    } & {str(record.get("source", {}).get("group")) for record in right}

    result = {
        "exact_overlap": exact,
        "near_overlap": len(near),
        "near_pairs": [(pair.left_id, pair.right_id, pair.score) for pair in near[:20]],
        "shared_source_groups": sorted(shared_groups),
    }
    log.info(
        "leakage audit: exact=%s near=%s shared_source_groups=%s",
        exact,
        len(near),
        len(shared_groups),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a complaint dataset")
    parser.add_argument("path", help="jsonl file to validate")
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--against", help="optional jsonl to audit for leakage")
    parser.add_argument("--report", help="optional path to write the summary json")
    args = parser.parse_args(argv)

    records = read_jsonl(Path(args.path))
    assert_dataset(records, split=args.split)
    summary = describe(records, split=args.split)
    log.info("validated %s: %s", args.path, json.dumps(summary, ensure_ascii=False))

    if args.against:
        summary["leakage"] = audit_leakage(records, read_jsonl(Path(args.against)))

    if args.report:
        Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
