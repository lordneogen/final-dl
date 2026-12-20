# Normalize text and labels consistently, and read/write JSONL records.
from __future__ import annotations

import json
import string
import unicodedata
from collections.abc import Iterable

_SEPARATORS = set(string.punctuation) | {
    "\u00a0",
    "\u2013",
    "\u2014",
    "\u2018",
    "\u2019",
    "\u201c",
    "\u201d",
    "\u00ab",
    "\u00bb",
    "\u2026",
    "\u2026",
}
_TRANSLATION = {ord(char): " " for char in _SEPARATORS}


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFC", text)
    cleaned = "".join(char if unicodedata.category(char)[0] != "C" else " " for char in decomposed)
    return " ".join(cleaned.split())


def normalize_label(value: str) -> str:
    collapsed = normalize_text(value).casefold()
    return "_".join(collapsed.replace("-", " ").split())


def tokenize(text: str) -> list[str]:
    spaced = normalize_text(text).translate(_TRANSLATION)
    return [token for token in spaced.casefold().split() if token]


def dedup_key(text: str) -> str:
    return " ".join(tokenize(text))


def char_ngrams(text: str, size: int = 5) -> set[str]:
    packed = " ".join(tokenize(text))
    if len(packed) <= size:
        return {packed} if packed else set()
    return {packed[index : index + size] for index in range(len(packed) - size + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    union = len(left | right)
    return overlap / union if union else 0.0


def read_jsonl(path) -> list[dict]:
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(payload)
    return records


def write_jsonl(path, records: Iterable[dict]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count
