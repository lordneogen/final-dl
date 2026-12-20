# Split approved records while keeping each source group within one split.
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from src.config import paths
from src.data.normalize import read_jsonl, write_jsonl
from src.data.schema import assert_dataset
from src.log import get_logger

log = get_logger("split")

RATIOS = {"train": 0.7, "validation": 0.15, "holdout": 0.15}


def group_records(records: Sequence[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        group = str(record.get("source", {}).get("group"))
        if group in {"None", ""}:
            raise ValueError(f"record {record.get('id')} has no source.group")
        grouped[group].append(dict(record))
    return grouped


def split_by_group(records: Sequence[dict], *, seed: int) -> dict[str, list[dict]]:
    grouped = group_records(records)
    groups = sorted(grouped)
    random.Random(seed).shuffle(groups)

    total = len(records)
    targets = {name: total * ratio for name, ratio in RATIOS.items()}
    result: dict[str, list[dict]] = {"train": [], "validation": [], "holdout": []}
    order = ["train", "validation", "holdout"]
    bucket = 0

    for group in groups:
        while bucket < len(order) - 1 and len(result[order[bucket]]) >= targets[order[bucket]]:
            bucket += 1
        result[order[bucket]].extend(grouped[group])

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split labelled complaints into train/validation/holdout")
    parser.add_argument("path", help="labelled jsonl of train-pool complaints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    records = read_jsonl(Path(args.path))
    out_dir = Path(args.out_dir) if args.out_dir else paths().processed
    out_dir.mkdir(parents=True, exist_ok=True)

    result = split_by_group(records, seed=args.seed)
    for name, split_records in result.items():
        assert_dataset(split_records, split="validation" if name == "validation" else "train")
        target = out_dir / f"{name}.jsonl"
        count = write_jsonl(target, split_records)
        groups = {str(record.get("source", {}).get("group")) for record in split_records}
        log.info("split %s: %s records from %s source groups -> %s", name, count, len(groups), target)

    sizes = {name: len(items) for name, items in result.items()}
    log.info("split summary seed=%s %s", args.seed, sizes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
