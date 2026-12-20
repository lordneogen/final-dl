# Parse QLoRA training arguments and invoke SFT with the quantized base configuration.
from __future__ import annotations

import argparse
import json

from src.config import load, paths
from src.experiment_log import append_run
from src.log import get_logger
from src.training.train_sft import train

log = get_logger("train_qlora")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning (4-bit NF4)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, help="defaults to the rank selected in configs/lora.yaml")
    parser.add_argument("--notes", default="")
    parser.add_argument("--train-file", help="override configs/training.yaml train_file (smoke runs)")
    parser.add_argument("--validation-file", help="override configs/training.yaml validation_file (smoke runs)")
    args = parser.parse_args(argv)

    rank = args.rank or load("lora").get("selected_rank")
    if not rank:
        raise ValueError("configs/lora.yaml has no selected_rank: select the rank on validation first")
    rank = int(rank)

    quantization = load("qlora")["quantization"]
    log.info("qlora quantization settings: %s", quantization)

    model_out = paths().root / "models" / "qlora" / f"rank{rank}-seed{args.seed}"
    run_id = f"qlora-r{rank}-s{args.seed}"
    try:
        result = train("qlora", rank=rank, seed=args.seed, model_out=model_out, notes=args.notes, train_file=args.train_file, validation_file=args.validation_file)
    except Exception as error:
        append_run(
            {
                "run_id": run_id,
                "method": "qlora",
                "rank": rank,
                "seed": args.seed,
                "status": "Failed",
                "error": f"{type(error).__name__}: {error}",
            }
        )
        raise

    append_run(
        {
            "run_id": run_id,
            "method": "qlora",
            "rank": rank,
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
