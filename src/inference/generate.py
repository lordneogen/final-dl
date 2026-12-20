# Load pretrained models and adapters, run token generation, and collect GPU timing and memory measurements.
from __future__ import annotations

import time
import subprocess
from dataclasses import dataclass
from typing import Any

import torch

from src.config import Taxonomy, config_value, load, taxonomy
from src.log import get_logger

log = get_logger("generate")


@dataclass
class GenerationResult:
    raw: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    batch_size: int = 1


# Read peak CUDA allocation and reservation counters when a GPU is available.
def memory_stats() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
    }


def gpu_runtime_stats() -> dict[str, float]:
    """Board-level GPU utilization as sampled by the installed NVIDIA driver."""
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=2
        ).strip().splitlines()[0]
        utilization, used, total = [float(x.strip()) for x in line.split(",")]
        return {"gpu_util_percent": utilization, "gpu_board_used_mb": used,
                "gpu_board_total_mb": total}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log.info("peak memory counters reset")


# Convert the configured quantization options into a BitsAndBytes configuration.
def build_quantization_config(quantization: dict[str, Any] | None):
    if not quantization:
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=bool(quantization.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quantization.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quantization.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=getattr(torch, str(quantization.get("bnb_4bit_compute_dtype", "bfloat16"))),
    )


# Load the pinned tokenizer and base model on the requested inference device.
def load_model(method: str, *, device_map: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = load("model")
    adapter_cfg = load("qlora" if method == "qlora" else "lora")
    revision = model_cfg.get("revision") or None
    name = model_cfg["base_model"]

    log.info("loading tokenizer %s revision=%s", name, revision)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)

    quantization = build_quantization_config(adapter_cfg.get("quantization"))
    dtype = None if quantization else getattr(torch, str(adapter_cfg.get("compute_dtype", "bfloat16")))

    log.info("loading model %s method=%s quantized=%s dtype=%s", name, method, quantization is not None, dtype)
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        quantization_config=quantization,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    log.info("model loaded in %.1fs", time.perf_counter() - load_started)
    model.eval()
    return model, tokenizer


# Load the trained PEFT adapter on top of the base model.
def attach_adapter(model, adapter_dir: str):
    from peft import PeftModel

    log.info("attaching adapter from %s", adapter_dir)
    return PeftModel.from_pretrained(model, adapter_dir)


# Read decoding controls from the active model configuration.
def generation_kwargs() -> dict[str, Any]:
    model_cfg = load("model")["generation"]
    return {
        "do_sample": bool(model_cfg["do_sample"]),
        "temperature": float(model_cfg["temperature"]) if model_cfg["do_sample"] else None,
        "top_p": float(model_cfg["top_p"]),
        "max_new_tokens": int(model_cfg["max_new_tokens"]),
        "pad_token_id": None,
    }


# Render and tokenize a batch, time generation and decode only the new tokens.
def generate_batch(
    model,
    tokenizer,
    messages_batch: list[list[dict[str, str]]],
) -> list[GenerationResult]:
    """A single CUDA forward/generate loop for a batch of independent complaints."""
    if not messages_batch:
        return []
    max_input_tokens = int(load("model")["generation"]["max_input_tokens"])
    # Preserve the full few-shot prompt.
    if any(m.get("role") == "user" and m.get("content", "").startswith("Examples:") for messages in messages_batch for m in messages):
        max_input_tokens = max(max_input_tokens, 2048)
    rendered = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                for messages in messages_batch]
    old_side = tokenizer.padding_side
    old_pad = tokenizer.pad_token
    try:
        # Left-padding keeps the end of each prompt aligned for causal batched generation.
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        encoded = tokenizer(rendered, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_input_tokens)
        # Transfer token IDs and attention masks to the same device as the model.
        inputs = {key: value.to(model.device) for key, value in encoded.items()}
        widths = encoded["attention_mask"].sum(dim=1).tolist()
        prefix_width = int(encoded["input_ids"].shape[1])
        kwargs = {key: value for key, value in generation_kwargs().items() if value is not None}
        kwargs["pad_token_id"] = tokenizer.pad_token_id
        kwargs["eos_token_id"] = tokenizer.eos_token_id
        kwargs["use_cache"] = True
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        # GPU synchronization around generation makes the measured duration comparable.
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, **kwargs)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = (time.perf_counter() - started) * 1000
        # Remove the padded input prefix; return generated continuation tokens only.
        generated = output[:, prefix_width:].cpu().tolist()
        eos = tokenizer.eos_token_id
        results = []
        for width, tokens in zip(widths, generated):
            if eos is not None and eos in tokens:
                tokens = tokens[:tokens.index(eos)+1]
            elif tokenizer.pad_token_id is not None and tokenizer.pad_token_id != eos:
                while tokens and tokens[-1] == tokenizer.pad_token_id:
                    tokens.pop()
            results.append(GenerationResult(tokenizer.decode(tokens, skip_special_tokens=True),
                                            elapsed, int(width), len(tokens), len(messages_batch)))
        return results
    finally:
        # Restore tokenizer state even if generation raises an exception.
        tokenizer.padding_side = old_side
        tokenizer.pad_token = old_pad


# Reuse the batched generation function for a single complaint.
def generate_json(model, tokenizer, messages: list[dict[str, str]], *, tax: Taxonomy | None = None) -> GenerationResult:
    return generate_batch(model, tokenizer, [messages])[0]


def inference_settings() -> dict[str, Any]:
    return {
        "generation": load("model")["generation"],
        "max_seq_len": load("model")["sequence"]["max_seq_len"],
        "few_shot_examples": config_value("few_shot_examples"),
    }
