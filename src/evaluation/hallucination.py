# Screen generated replies for potential unsupported factual details.
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from src.config import config_value
from src.data.normalize import tokenize


@dataclass
class HallucinationScreen:
    id: str
    method: str
    flagged: bool
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _digit_groups(text: str) -> set[str]:
    groups: set[str] = set()
    current: list[str] = []
    for char in text:
        if char.isdigit():
            current.append(char)
        elif current:
            groups.add("".join(current))
            current = []
    if current:
        groups.add("".join(current))
    return groups


def load_lexicons() -> dict[str, set[str]]:
    section = config_value("hallucination")
    return {
        "brands": {str(item).casefold() for item in section.get("brands", [])},
        "dates": {
            str(item).casefold()
            for item in list(section.get("month_words", [])) + list(section.get("relative_date_words", []))
        },
    }


# Flag candidate unsupported details using configured lexical and number checks.
def screen_reply(
    record_id: str,
    method: str,
    complaint_text: str,
    reply: str,
    *,
    lexicons: Mapping[str, set[str]] | None = None,
) -> HallucinationScreen:
    lexicons = lexicons or load_lexicons()
    complaint_tokens = set(tokenize(complaint_text))
    reply_tokens = set(tokenize(reply))
    signals: list[str] = []

    invented_numbers = _digit_groups(reply) - _digit_groups(complaint_text)
    if invented_numbers:
        signals.append(f"number_not_in_complaint:{sorted(invented_numbers)[:5]}")

    invented_brands = sorted((reply_tokens & lexicons["brands"]) - complaint_tokens)
    if invented_brands:
        signals.append(f"brand_not_in_complaint:{invented_brands}")

    invented_dates = sorted((reply_tokens & lexicons["dates"]) - complaint_tokens)
    if invented_dates:
        signals.append(f"date_not_in_complaint:{invented_dates}")

    return HallucinationScreen(id=record_id, method=method, flagged=bool(signals), signals=signals)


def hallucination_rate(annotations: Iterable[dict]) -> dict[str, Any]:
    rows = list(annotations)
    if not rows:
        raise ValueError("no hallucination annotations supplied")

    flagged = 0
    reasons: Counter[str] = Counter()
    for row in rows:
        if bool(row.get("hallucination")):
            flagged += 1
            if row.get("reason"):
                reasons[str(row.get("reason"))] += 1

    return {
        "annotated": len(rows),
        "with_hallucination": flagged,
        "hallucination_rate": round(flagged / len(rows), 6),
        "reasons": dict(reasons),
    }
