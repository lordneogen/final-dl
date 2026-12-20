# Identify exact and near-duplicate review text using normalized character n-grams.
from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from src.data.normalize import char_ngrams, dedup_key, jaccard
from src.log import get_logger

log = get_logger("dedupe")

SKETCH_SIZE = 20
NEAR_THRESHOLD = 0.8
NGRAM_SIZE = 5


@dataclass(frozen=True)
class DuplicatePair:
    left: int
    right: int
    score: float
    left_id: str
    right_id: str


def _sketch(shingles: set[int], size: int = SKETCH_SIZE) -> set[int]:
    return set(sorted(shingles)[:size])


def _hashed_ngrams(text: str) -> set[int]:
    return {zlib.crc32(gram.encode("utf-8")) for gram in char_ngrams(text, NGRAM_SIZE)}


# Keep the first record for each normalized-text key.
def drop_exact_duplicates(records: Sequence[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    kept: list[dict] = []
    for record in records:
        key = dedup_key(str(record.get("text", "")))
        if key in seen:
            continue
        seen.add(key)
        kept.append(dict(record))
    removed = len(records) - len(kept)
    if removed:
        log.info("exact dedupe dropped %s records, %s kept", removed, len(kept))
    return kept, removed


# Compare candidate text pairs and retain those above the Jaccard threshold.
def find_near_duplicates(
    records: Sequence[dict],
    *,
    threshold: float = NEAR_THRESHOLD,
) -> list[DuplicatePair]:
    index: dict[int, list[int]] = defaultdict(list)
    sketches: list[set[int]] = []

    for position, record in enumerate(records):
        hashed = _hashed_ngrams(str(record.get("text", "")))
        sketch = _sketch(hashed)
        sketches.append(sketch)
        for token in sketch:
            index[token].append(position)

    candidates: set[tuple[int, int]] = set()
    for positions in index.values():
        if len(positions) < 2:
            continue
        for left_index, left in enumerate(positions):
            for right in positions[left_index + 1 :]:
                candidates.add((left, right))

    log.info("near-duplicate search: %s candidate pairs from %s records", len(candidates), len(records))
    pairs: list[DuplicatePair] = []
    for left, right in sorted(candidates):
        left_grams = char_ngrams(str(records[left].get("text", "")), NGRAM_SIZE)
        right_grams = char_ngrams(str(records[right].get("text", "")), NGRAM_SIZE)
        score = jaccard(left_grams, right_grams)
        if score >= threshold:
            pairs.append(
                DuplicatePair(
                    left=left,
                    right=right,
                    score=round(score, 4),
                    left_id=str(records[left].get("id", left)),
                    right_id=str(records[right].get("id", right)),
                )
            )
    return pairs
