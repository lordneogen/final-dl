# Summarize the collected dataset and source/language distributions.
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.config import taxonomy
from src.data.language import guess_language
from src.data.normalize import normalize_text, read_jsonl, tokenize
from src.log import get_logger

log = get_logger("inventory")


def inventory(paths: list[Path]) -> dict[str, object]:
    tax = taxonomy()
    records: list[dict] = []
    for path in paths:
        before = len(records)
        records.extend(read_jsonl(path))
        log.info("%s: %s records", path, len(records) - before)

    languages: Counter[str] = Counter()
    needs_review = 0
    by_group: Counter[str] = Counter()
    short = 0

    for record in records:
        text = normalize_text(str(record.get("text", "")))
        guess = guess_language(text, tax)
        languages[guess.language] += 1
        needs_review += int(guess.needs_review)
        by_group[str(record.get("group"))] += 1
        if len(tokenize(text)) < 4:
            short += 1

    lengths = sorted(len(tokenize(str(record.get("text", "")))) for record in records)
    median = lengths[len(lengths) // 2] if lengths else 0

    return {
        "records": len(records),
        "languages": dict(languages),
        "needs_review": needs_review,
        "short_records": short,
        "median_tokens": median,
        "groups": len(by_group),
        "by_group": dict(by_group),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inventory raw collected complaint candidates")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", help="optional json report path")
    args = parser.parse_args(argv)

    report = inventory([Path(item) for item in args.paths])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
