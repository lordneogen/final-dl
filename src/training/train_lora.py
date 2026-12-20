# Parse the LoRA training arguments and invoke the shared SFT implementation.
from __future__ import annotations

import argparse
import json

from src.config import load, paths
from src.experiment_log import append_run
from src.log import get_logger
from src.training.train_sft import train

log = get_logger("train_lora")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning")
    parser.add_argument("--rank", type=int, required=True, choices=[8, 32])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--notes", default="")
    parser.add_argument("--train-file", help="override configs/training.yaml train_file (smoke runs)")
    parser.add_argument("--validation-file", help="override configs/training.yaml validation_file (smoke runs)")
    args = parser.parse_args(argv)

    ranks = load("lora")["ranks"]
    if args.rank not in ranks:
        raise ValueError(f"rank {args.rank} is not in configs/lora.yaml ranks {ranks}")

    model_out = paths().root / "models" / "lora" / f"rank{args.rank}-seed{args.seed}"
    run_id = f"lora-r{args.rank}-s{args.seed}"
    try:
        result = train(
            "lora",
            rank=args.rank,
            seed=args.seed,
            model_out=model_out,
            notes=args.notes,
            train_file=args.train_file,
            validation_file=args.validation_file,
        )
    except Exception as error:
        append_run(
            {
                "run_id": run_id,
                "method": "lora",
                "rank": args.rank,
                "seed": args.seed,
                "status": "Failed",
                "error": f"{type(error).__name__}: {error}",
            }
        )
        raise

    append_run(
        {
            "run_id": run_id,
            "method": "lora",
            "rank": args.rank,
            "seed": args.seed,
            "epochs": result["epochs"],
            "train_loss": result["train_loss"],
            "val_loss": result["val_loss"],
            "training_time_s": result["training_time_s"],
            "peak_train_memory_mb": result["peak_train_memory_mb"],
            "trainable_parameters": int(result["trainable_parameters"]),
            "total_parameters": int(result["total_parameters"]),
            "trainable_percent": result["trainable_percent"],
            "status": "Completed",
            "notes": args.notes,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
