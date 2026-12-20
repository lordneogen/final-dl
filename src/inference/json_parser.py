# Extract JSON from generated text and validate its structure and taxonomy codes.
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.config import Taxonomy, taxonomy

MAX_SCAN = 20000


@dataclass(frozen=True)
class ParsedOutput:
    raw: str
    payload: dict[str, Any] | None
    schema_valid: bool
    error: str | None

    @property
    def parsed(self) -> bool:
        return self.payload is not None


# Find a candidate JSON object in the generated text.
def extract_json_object(text: str) -> dict[str, Any] | None:
    scanned = text[:MAX_SCAN]
    start = scanned.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(scanned)):
            char = scanned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = scanned[start : index + 1]
                    try:
                        payload = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(payload, dict):
                        return payload
                    break
        start = scanned.find("{", start + 1)
    return None


# Check required keys, value types and allowed category codes.
def validate_payload(payload: dict[str, Any], tax: Taxonomy | None = None) -> str | None:
    tax = tax or taxonomy()
    for field in tax.required_fields:
        if field not in payload:
            return f"missing field {field}"

    for field in ("product", "problem_type", "customer_request", "language"):
        value = payload.get(field)
        if not isinstance(value, str):
            return f"{field} is not a string"
        if value not in tax.allowed(field):
            return f"{field} value {value!r} is outside the fixed taxonomy"

    reply = payload.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        return "reply must be a non-empty string"

    return None


# Return both parsed content and validation status so malformed results remain observable.
def parse_model_output(text: str, tax: Taxonomy | None = None) -> ParsedOutput:
    tax = tax or taxonomy()
    payload = extract_json_object(text)
    if payload is None:
        return ParsedOutput(raw=text, payload=None, schema_valid=False, error="no parseable JSON object")

    problem = validate_payload(payload, tax)
    if problem:
        return ParsedOutput(raw=text, payload=payload, schema_valid=False, error=problem)

    return ParsedOutput(raw=text, payload=payload, schema_valid=True, error=None)
