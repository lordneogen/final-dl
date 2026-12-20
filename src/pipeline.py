# Validate individual inputs, invoke a generator and normalize its parsed output for the demo.
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from src.config import taxonomy
from src.data.language import guess_language
from src.data.normalize import normalize_label, normalize_text
from src.evaluation.hallucination import load_lexicons, screen_reply
from src.inference.json_parser import ParsedOutput, parse_model_output
from src.log import get_logger

log = get_logger("pipeline")

MIN_CHARS = 3
MAX_CHARS = 2000


class InputRejected(Exception):
    pass


@dataclass
class PipelineResult:
    complaint: str
    product: str | None = None
    problem_type: str | None = None
    customer_request: str | None = None
    language: str | None = None
    reply: str | None = None
    detected_language: str | None = None
    schema_valid: bool = False
    parse_error: str | None = None
    hallucination_signals: list[str] = field(default_factory=list)
    latency_ms: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_input(complaint: str) -> str:
    text = normalize_text(complaint or "")
    if len(text) < MIN_CHARS:
        raise InputRejected(f"complaint is shorter than {MIN_CHARS} characters")
    if len(text) > MAX_CHARS:
        raise InputRejected(f"complaint is longer than {MAX_CHARS} characters")
    return text


def normalize_parsed(payload: dict[str, Any]) -> dict[str, Any]:
    tax = taxonomy()
    normalized = dict(payload)
    for field_name in ("product", "problem_type", "customer_request", "language"):
        value = payload.get(field_name)
        if isinstance(value, str):
            cleaned = normalize_label(value)
            if cleaned != value and cleaned in tax.allowed(field_name):
                log.info("normalized %s %r -> %r", field_name, value, cleaned)
            normalized[field_name] = cleaned
    return normalized


def analyze(complaint: str, generate: Callable[[str], str]) -> PipelineResult:
    text = validate_input(complaint)
    detection = guess_language(text)
    log.info(
        "input accepted chars=%s detected_language=%s needs_review=%s",
        len(text),
        detection.language,
        detection.needs_review,
    )

    raw = generate(text)
    parsed: ParsedOutput = parse_model_output(raw)
    warnings: list[str] = []

    if detection.needs_review:
        warnings.append(f"language_rule_low_confidence:{detection.reason}")

    if not parsed.parsed:
        log.warning("model output rejected: %s", parsed.error)
        return PipelineResult(
            complaint=text,
            detected_language=detection.language,
            schema_valid=False,
            parse_error=parsed.error,
            warnings=warnings,
        )

    payload = normalize_parsed(parsed.payload or {})
    reparsed = parse_model_output(json.dumps(payload, ensure_ascii=False))
    if not reparsed.schema_valid:
        log.warning("normalized output still fails schema: %s", reparsed.error)
        return PipelineResult(
            complaint=text,
            detected_language=detection.language,
            schema_valid=False,
            parse_error=reparsed.error,
            warnings=warnings,
        )

    reply = str(payload.get("reply", ""))
    screen = screen_reply("demo", "pipeline", text, reply, lexicons=load_lexicons())
    if screen.flagged:
        warnings.append("hallucination_screen:" + ";".join(screen.signals))
        log.info("hallucination screen flagged %s", screen.signals)

    if payload.get("language") != detection.language:
        warnings.append(f"language_disagreement:model={payload.get('language')} rule={detection.language}")

    return PipelineResult(
        complaint=text,
        product=payload.get("product"),
        problem_type=payload.get("problem_type"),
        customer_request=payload.get("customer_request"),
        language=payload.get("language"),
        reply=reply,
        detected_language=detection.language,
        schema_valid=True,
        hallucination_signals=screen.signals,
        warnings=warnings,
    )
