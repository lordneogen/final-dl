# Build the task instruction, optional few-shot examples and complaint chat messages.
from __future__ import annotations

import json
from typing import Any

from src.config import Taxonomy, load, taxonomy

MAX_FEW_SHOT = 5


# Describe the required answer format and allowed taxonomy values.
def instructions(tax: Taxonomy | None = None) -> str:
    tax = tax or taxonomy()
    return (
        "You are a customer support assistant.\n"
        "Analyze the complaint and return a valid JSON object.\n"
        "Return only JSON. Do not add explanations or markdown fences.\n"
        "\n"
        f"Allowed product: {', '.join(tax.products)}\n"
        f"Allowed problem_type: {', '.join(tax.problem_types)}\n"
        f"Allowed customer_request: {', '.join(tax.customer_requests)}\n"
        f"Allowed language: {', '.join(tax.languages)}\n"
        "\n"
        "JSON object fields: product, problem_type, customer_request, language, reply.\n"
        "Use only the allowed values above, in lowercase, exactly as written.\n"
        "Do not invent brands, order numbers, dates or amounts that the complaint does not contain.\n"
        "Write reply in the same language as the complaint; for a mixed complaint answer in the "
        "dominant language of the complaint.\n"
        "If a complaint mentions a language mix of Kazakh and Russian, set language to mixed."
    )


# Render labeled demonstrations as text for the few-shot baseline.
def example_block(examples: list[dict[str, Any]]) -> str:
    if not examples:
        return ""
    lines = ["Examples:"]
    for example in examples:
        payload = {key: example["output"][key] for key in ("product", "problem_type", "customer_request", "language", "reply")}
        lines.append(f"Complaint:\n{example['input']}\nOutput:\n{json.dumps(payload, ensure_ascii=False)}")
    return "\n\n".join(lines)


def load_examples(limit: int = MAX_FEW_SHOT) -> list[dict[str, Any]]:
    examples = load("prompt_examples")["examples"]
    if not isinstance(examples, list) or not examples:
        raise ValueError("configs/prompt_examples.yaml must define at least one example")
    if limit > MAX_FEW_SHOT:
        raise ValueError(f"the experiment allows at most {MAX_FEW_SHOT} few-shot examples")
    if limit > len(examples):
        raise ValueError(f"configs/prompt_examples.yaml has only {len(examples)} examples, asked for {limit}")
    return examples[:limit]


# Combine instructions, optional demonstrations and the current complaint into chat roles.
def build_messages(
    complaint: str,
    *,
    examples: list[dict[str, Any]] | None = None,
    tax: Taxonomy | None = None,
) -> list[dict[str, str]]:
    tax = tax or taxonomy()
    blocks = [instructions(tax)]
    if examples:
        blocks.append(example_block(examples))
    blocks.append(f"Complaint:\n{complaint}\nOutput:")
    return [{"role": "system", "content": "\n\n".join(blocks[:1])}, {"role": "user", "content": "\n\n".join(blocks[1:])}]
