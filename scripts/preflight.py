# Collect environment, hardware, configuration and dataset availability checks before training.
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT, load
from src.data.normalize import read_jsonl
from src.log import get_logger

log = get_logger("preflight")

REQUIRED_CONFIGS = ["model", "taxonomy", "training", "lora", "qlora", "evaluation", "sources", "prompt_examples"]


def module_version(name: str) -> str:
    try:
        module = __import__(name)
    except Exception as error:
        return f"missing ({type(error).__name__})"
    return str(getattr(module, "__version__", "unknown"))


def cuda_report() -> dict[str, Any]:
    report: dict[str, Any] = {}
    try:
        import torch
    except Exception as error:
        report["torch"] = f"missing ({type(error).__name__})"
        return report

    report["torch"] = torch.__version__
    report["torch_cuda_builtin"] = torch.version.cuda
    report["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        report["device_name"] = torch.cuda.get_device_name(0)
        report["device_capability"] = ".".join(str(part) for part in torch.cuda.get_device_capability(0))
        report["device_total_memory_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 1)
        report["bf16_supported"] = torch.cuda.is_bf16_supported()
    return report


def nvidia_smi() -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable ({error})"
    if completed.returncode != 0:
        return f"failed: {completed.stderr.strip()[:200]}"
    return completed.stdout.strip()


def configs_report() -> dict[str, Any]:
    missing = [name for name in REQUIRED_CONFIGS if not (REPO_ROOT / "configs" / f"{name}.yaml").exists()]
    model = load("model")
    return {
        "missing_configs": missing,
        "base_model": model["base_model"],
        "revision_pinned": bool(model.get("revision")),
        "max_seq_len": model["sequence"]["max_seq_len"],
        "max_new_tokens": model["generation"]["max_new_tokens"],
    }


def dataset_report() -> dict[str, Any]:
    training = load("training")
    evaluation = load("evaluation")
    report: dict[str, Any] = {}
    for key, relative in (
        ("train", training["train_file"]),
        ("validation", training["validation_file"]),
        ("test_complaints", evaluation["test_complaints"]),
        ("test_labels", evaluation["test_labels"]),
    ):
        path = REPO_ROOT / relative
        if not path.exists():
            report[key] = {"path": relative, "exists": False}
            continue
        records = read_jsonl(path)
        report[key] = {"path": relative, "exists": True, "records": len(records)}
    return report


def build_report() -> dict[str, Any]:
    usage = shutil.disk_usage(REPO_ROOT)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "disk_free_gb": round(usage.free / 1024**3, 1),
        "disk_total_gb": round(usage.total / 1024**3, 1),
        "cuda": cuda_report(),
        "nvidia_smi": nvidia_smi(),
        "libraries": {
            "transformers": module_version("transformers"),
            "peft": module_version("peft"),
            "trl": module_version("trl"),
            "datasets": module_version("datasets"),
            "accelerate": module_version("accelerate"),
            "bitsandbytes": module_version("bitsandbytes"),
        },
        "configs": configs_report(),
        "datasets": dataset_report(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the environment before an experiment")
    parser.add_argument("--write", action="store_true", help="write reports/env.txt")
    parser.add_argument("--require-gpu", action="store_true", help="fail unless CUDA is usable")
    args = parser.parse_args(argv)

    report = build_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.write:
        out_path = REPO_ROOT / "reports" / "env.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("environment written to %s", out_path)

    problems: list[str] = []
    if report["configs"]["missing_configs"]:
        problems.append(f"missing configs: {report['configs']['missing_configs']}")
    if not report["configs"]["revision_pinned"]:
        problems.append("configs/model.yaml revision is not pinned")
    if report["configs"]["base_model"] != "Qwen/Qwen2.5-1.5B-Instruct":
        problems.append("base model is not the one fixed in the assignment")
    if args.require_gpu and not report["cuda"].get("cuda_available"):
        problems.append("CUDA is not available but --require-gpu was set")

    for problem in problems:
        log.warning("preflight problem: %s", problem)

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
