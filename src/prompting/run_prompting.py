# Run and record the few-shot prompting baseline without training weights.
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import paths
from src.experiment_log import append_run
from src.inference.generate import inference_settings, load_model, memory_stats
from src.inference.predict import load_complaints, predict_dataset
from src.log import get_logger
from src.prompting.prompt_template import load_examples

log = get_logger("run_prompting")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Few-shot prompting baseline")
    parser.add_argument("--input", required=True, help="jsonl with id and text")
    parser.add_argument("--out", required=True)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    from src.stop_control import install, requested
    install()
    complaints = load_complaints(Path(args.input))
    if args.limit:
        complaints = complaints[: args.limit]

    examples = load_examples(args.examples)
    log.info(
        "prompting run: %s complaints, %s examples, settings=%s",
        len(complaints),
        len(examples),
        inference_settings(),
    )

    model, tokenizer = load_model("prompting")
    if requested():
        return 130
    out_path = Path(args.out) if Path(args.out).is_absolute() else paths().root / args.out
    predict_dataset(
        model,
        tokenizer,
        complaints,
        examples=examples,
        out_path=out_path,
        method="prompting",
        seed=args.seed,
    )
    memory = memory_stats()
    append_run(
        {
            "run_id": args.run_id,
            "method": "prompting",
            "seed": args.seed,
            "peak_inference_memory_mb": memory.get("peak_allocated_mb"),
            "status": "Completed",
            "notes": f"predictions={out_path}",
        }
    )
    log.info("prompting run finished memory=%s", memory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
