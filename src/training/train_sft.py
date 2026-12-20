# Prepare training examples, attach adapters and run supervised fine-tuning.
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from src.config import load, paths
from src.data.normalize import read_jsonl
from src.inference.generate import build_quantization_config, memory_stats, reset_peak_memory
from src.log import get_logger
from src.prompting.prompt_template import build_messages

log = get_logger("train")

COMPLETION_FIELD_ORDER = ("product", "problem_type", "customer_request", "language", "reply")


# Serialize the target response with a stable field order.
def completion_text(record: dict[str, Any]) -> str:
    payload = {name: record[name] for name in COMPLETION_FIELD_ORDER}
    return json.dumps(payload, ensure_ascii=False)


# Render the complaint and instruction content for the prompt/completion helper.
def prompt_text(record: dict[str, Any]) -> str:
    messages = build_messages(str(record["text"]))
    return "\n\n".join(message["content"] for message in messages)


# Convert reference records into separate instruction and completion strings.
def to_prompt_completion(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"prompt": prompt_text(record), "completion": completion_text(record)} for record in records]


# Count trainable and total model parameters using requires_grad.
def describe_parameters(model) -> dict[str, float]:
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if total == 0:
        raise ValueError("model reports zero parameters")
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100.0 * trainable / total, 4),
    }


# Use the configured rank, alpha ratio, dropout and target projection modules.
def lora_config(method: str, rank: int):
    from peft import LoraConfig

    section = load("qlora" if method == "qlora" else "lora")
    alpha = rank * int(section.get("alpha_ratio", 2))

    log.info("lora config method=%s rank=%s alpha=%s targets=%s", method, rank, alpha, section["target_modules"])
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=float(section.get("lora_dropout", 0.05)),
        target_modules=list(section["target_modules"]),
        bias=str(section.get("bias", "none")),
        modules_to_save=list(section.get("modules_to_save") or []) or None,
    )


# Load the pinned base model and prepare quantized weights for QLoRA when configured.
def load_base_model(method: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = load("model")
    adapter_cfg = load("qlora" if method == "qlora" else "lora")
    revision = model_cfg.get("revision") or None
    quantization = build_quantization_config(adapter_cfg.get("quantization"))
    dtype = None if quantization else getattr(torch, str(adapter_cfg.get("compute_dtype", "bfloat16")))

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model"], revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        revision=revision,
        quantization_config=quantization,
        torch_dtype=dtype,
        device_map={"": torch.cuda.current_device()},
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    model.config.use_cache = False
    if quantization:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(load("training")["gradient_checkpointing"]),
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    return model, tokenizer


# Map the experiment YAML settings to the TRL trainer arguments.
def sft_config(method: str, seed: int, output_dir: Path, rank: int):
    from trl import SFTConfig

    training = load("training")
    return SFTConfig(
        output_dir=str(output_dir),
        seed=seed,
        data_seed=seed,
        num_train_epochs=int(training["epochs"]),
        learning_rate=float(training["learning_rate"]),
        lr_scheduler_type=str(training["lr_scheduler_type"]),
        warmup_ratio=float(training["warmup_ratio"]),
        weight_decay=float(training["weight_decay"]),
        per_device_train_batch_size=int(training["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(training.get("per_device_eval_batch_size", training["per_device_train_batch_size"])),
        dataloader_num_workers=int(training.get("dataloader_num_workers", 4)),
        dataloader_pin_memory=True,
        dataloader_persistent_workers=int(training.get("dataloader_num_workers", 4)) > 0,
        dataset_num_proc=int(training.get("dataset_num_proc", 4)),
        group_by_length=True,
        prediction_loss_only=True,
        label_names=["labels"],
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        max_grad_norm=float(training["max_grad_norm"]),
        optim=str(training["optimizer"]),
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        # Non-reentrant checkpointing preserves adapter gradients with frozen embeddings.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=str(load("qlora" if method == "qlora" else "lora").get("compute_dtype", "bfloat16")) == "bfloat16",
        logging_steps=int(training["logging_steps"]),
        save_strategy=str(training["save_strategy"]),
        eval_strategy=str(training["eval_strategy"]),
        load_best_model_at_end=True,
        metric_for_best_model=str(training["early_stopping"]["metric"]),
        greater_is_better=False,
        packing=False,
        max_seq_length=int(load("model")["sequence"]["max_seq_len"]),
        logging_first_step=True,
        save_total_limit=3,
        report_to=[],
    )


# Load the designated datasets, initialize the adapter, run the Trainer and save results.
def train(
    method: str,
    *,
    rank: int,
    seed: int,
    model_out: Path,
    notes: str = "",
    train_file: str | None = None,
    validation_file: str | None = None,
) -> dict[str, Any]:
    from datasets import Dataset
    from peft import get_peft_model
    from trl import SFTTrainer
    from transformers import EarlyStoppingCallback, set_seed
    from src.live_metrics import LiveRun
    from src.training.live_callback import LiveTrainingCallback

    from src.stop_control import install, requested
    from src.training.checkpoints import latest_checkpoint
    install()
    training = load("training")
    train_records = read_jsonl(paths().root / (train_file or training["train_file"]))
    validation_records = read_jsonl(paths().root / (validation_file or training["validation_file"]))
    log.info(
        "training %s rank=%s seed=%s train=%s validation=%s",
        method,
        rank,
        seed,
        len(train_records),
        len(validation_records),
    )

    set_seed(seed)
    model, tokenizer = load_base_model(method)
    from peft import PeftModel
    from src.experiment_context import read_metadata, run_root
    from src.training.checkpoints import latest_checkpoint

    # Warm-starting loads adapter weights from another run; it does not by itself restore optimizer state.
    warm_id = read_metadata(paths().root).get("warm_start_from")
    adapter = None

    if warm_id:
        source = (
            run_root(warm_id)
            / "models"
            / method
            / f"rank{rank}-seed{seed}"
        )

        if (source / "adapter_config.json").exists() and (
            (source / "adapter_model.safetensors").exists()
            or (source / "adapter_model.bin").exists()
        ):
            adapter = source
        else:
            adapter = latest_checkpoint(source)

    # Reuse a compatible saved adapter or initialize a new low-rank adapter.
    if adapter is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter),
            is_trainable=True,
        )
        log.info("Continuing training from %s", adapter)
    else:
        if warm_id:
            log.warning("Old adapter not found; training from scratch")

        model = get_peft_model(model, lora_config(method, rank))

    parameters = describe_parameters(model)
    log.info("parameters: %s", parameters)

    # Serialize the reference answer in the same chat format used for the model.
    def formatted(record):
        messages = build_messages(str(record["text"]))
        messages.append({"role": "assistant", "content": completion_text(record)})
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}
    # Validation records are held out of the training Dataset and passed separately.
    dataset = Dataset.from_list([formatted(r) for r in train_records])
    eval_dataset = Dataset.from_list([formatted(r) for r in validation_records])

    model_out.mkdir(parents=True, exist_ok=True)
    reset_peak_memory()
    started = time.perf_counter()
    live = LiveRun("training", method, rank, seed)
    # This diagnostic is sampled only from validation, not the final test set.
    sample_count = min(len(validation_records), max(0, int(training.get("live_validation_samples", 12))))
    sample = random.Random(42).sample(validation_records, sample_count)
    try:
        trainer = SFTTrainer(
            model=model,
            args=sft_config(method, seed, model_out, rank),
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            callbacks=[LiveTrainingCallback(live, tokenizer, sample), EarlyStoppingCallback(early_stopping_patience=int(training["early_stopping"]["patience"]))],
        )
        if requested():
            raise SystemExit(130)
        checkpoint = None if os.getenv("DL_FORCE")=="1" else latest_checkpoint(model_out)
        if checkpoint:
            log.info("resuming training from %s", checkpoint)
        # Resume a checkpoint of this run when one is available.
        history = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        if requested():
            log.info("paused: the latest checkpoint will be reused on resume")
            raise SystemExit(130)
    except BaseException:
        if requested():
            live.record(status=3)
        else:
            live.finish(False)
        raise
    training_seconds = time.perf_counter() - started

    metrics = history.metrics if isinstance(history.metrics, dict) else {}
    log.info("training finished in %.1fs metrics=%s", training_seconds, metrics)

    trainer.save_model(str(model_out))
    tokenizer.save_pretrained(str(model_out))

    train_loss = metrics.get("train_loss")
    val_loss = min(
        (item["eval_loss"] for item in trainer.state.log_history if "eval_loss" in item),
        default=None,
    )
    if val_loss is None:
        evaluation = trainer.evaluate()
        val_loss = evaluation.get("eval_loss")
        metrics.update(evaluation)

    memory = memory_stats()
    result = {
        "method": method,
        "rank": rank,
        "seed": seed,
        "epochs": int(training["epochs"]),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "training_time_s": round(training_seconds, 1),
        "peak_train_memory_mb": memory.get("peak_allocated_mb"),
        "peak_reserved_memory_mb": memory.get("peak_reserved_mb"),
        "model_dir": str(model_out),
        "notes": notes,
        **parameters,
    }
    (model_out / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    live.record(train_loss=train_loss, eval_loss=val_loss)
    live.finish()
    log.info("saved adapter and result to %s", model_out)
    return result
