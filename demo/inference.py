# Command-line demonstration: initialize a chosen model and analyze a complaint.
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import paths
from src.inference.generate import attach_adapter, load_model
from src.pipeline import analyze
from src.prompting.prompt_template import build_messages


def build_generator(method: str, adapter_dir: str | None, examples: int):
    from src.inference.generate import generate_json

    model, tokenizer = load_model(method)
    if adapter_dir:
        model = attach_adapter(model, adapter_dir)

    chosen = None
    if examples:
        from src.prompting.prompt_template import load_examples

        chosen = load_examples(examples)

    def generate(complaint: str) -> str:
        messages = build_messages(complaint, examples=chosen)
        return generate_json(model, tokenizer, messages).raw

    return generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One command complaint analysis")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", help="text file with a single complaint")
    parser.add_argument("--method", choices=["prompting", "lora", "qlora"], default="prompting")
    parser.add_argument("--adapter", help="adapter directory, e.g. models/lora/rank32-seed42")
    parser.add_argument("--examples", type=int, default=5, help="0 for fine-tuned adapters")
    args = parser.parse_args(argv)

    complaint = args.text if args.text else Path(args.file).read_text(encoding="utf-8")
    adapter = args.adapter
    if adapter and not Path(adapter).is_absolute():
        adapter = str(paths().root / adapter)

    generate = build_generator(args.method, adapter, args.examples)
    result = analyze(complaint, generate)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.schema_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
