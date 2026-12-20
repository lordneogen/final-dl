# Command-line entry point for inference with a saved LoRA or QLoRA adapter.
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import paths
from src.experiment_log import append_run
from src.inference.generate import attach_adapter, load_model, memory_stats
from src.inference.predict import load_complaints, predict_dataset
from src.log import get_logger

log = get_logger("run_adapter")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inference with a trained adapter")
    parser.add_argument("--method", choices=["lora", "qlora"], required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--examples", type=int, default=0, help="fine-tuned arms stay zero-shot by default")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args(argv)
    if args.rank is None:
        import re
        match = re.search(r"rank(\d+)-seed", args.adapter_dir)
        if match: args.rank = int(match.group(1))

    from src.stop_control import install, requested
    install()
    complaints = load_complaints(Path(args.input))
    if args.limit:
        complaints = complaints[: args.limit]

    examples = None
    if args.examples:
        from src.prompting.prompt_template import load_examples

        examples = load_examples(args.examples)

    model, tokenizer = load_model(args.method)
    model = attach_adapter(model, args.adapter_dir)

    if requested():
        return 130
    out_path = Path(args.out) if Path(args.out).is_absolute() else paths().root / args.out
    predict_dataset(
        model,
        tokenizer,
        complaints,
        examples=examples,
        out_path=out_path,
        method=args.method,
        seed=args.seed,
        rank=args.rank,
    )
    memory = memory_stats()
    append_run(
        {
            "run_id": args.run_id,
            "method": args.method,
            "rank": args.rank,
            "seed": args.seed,
            "peak_inference_memory_mb": memory.get("peak_allocated_mb"),
            "status": "Completed",
            "notes": f"inference predictions={out_path}",
        }
    )
    log.info("adapter run finished method=%s memory=%s", args.method, memory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
