# Generate predictions in batches, save recovery state and record live progress.
from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from src.inference.batching import adaptive_batches, batch_size
from src.inference.generate import generate_batch, memory_stats, reset_peak_memory, gpu_runtime_stats
from src.inference.json_parser import parse_model_output
from src.log import get_logger
from src.prompting.prompt_template import build_messages
from src.live_metrics import LiveRun

log = get_logger("predict")


# Coordinate batching, warmup, partial-file resume and JSONL prediction writing.
def predict_dataset(
    model, tokenizer, complaints: Sequence[dict], *,
    examples: list[dict[str, Any]] | None, out_path: Path, method: str,
    seed: int, warmup: int = 30, rank: int | None = None,
) -> list[dict]:
    from src.stop_control import install, requested as stop_requested
    install()
    reset_peak_memory()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    live = LiveRun("prediction", method, rank=rank, seed=seed, name=out_path.stem)
    validation = "validation" in out_path.stem
    reference = {str(c["id"]): c for c in complaints} if validation else {}
    from src.evaluation.metrics import score_prediction
    from src.config import taxonomy
    tax = taxonomy()
    if any(not all(f in c for f in tax.scored_fields) for c in reference.values()):
        reference = {}
    requested = batch_size()
    size = requested
    live.record(step=0, total_steps=len(complaints), progress=0, batch_size=requested)
    log.info("batched prediction starting: %s complaints, requested batch size=%s", len(complaints), requested)

    def generate(part):
        messages = [build_messages(str(row["text"]), examples=examples) for row in part]
        return generate_batch(model, tokenizer, messages)

    def is_oom(exc):
        return isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in str(exc).lower() and "cuda" in str(exc).lower())

    def recover(reduced_size):
        nonlocal size
        size = reduced_size
        gc.collect()
        torch.cuda.empty_cache()
        log.warning("CUDA memory pressure; reducing batch size to %s", size)
        live.record(batch_size=size)

    records = []
    valid = 0
    tmp = out_path.with_name(out_path.name + ".partial")
    if tmp.exists() and os.getenv("DL_FORCE")!="1":
        from src.inference.resume import read_prefix
        records = read_prefix(tmp, complaints, method, seed, requested_batch_size=requested)
        valid = sum(int(r["valid_json"]) for r in records)
        log.info("resuming prediction at %s/%s", len(records), len(complaints))
    score_sum = sum(score_prediction(r, reference[r["id"]]).mean for r in records) if reference else 0
    try:
        # Warm up the real batch kernel, not 30 separate autoregressive calls.
        if stop_requested():
            raise SystemExit(130)
        if warmup and complaints and not records:
            log.info("GPU warmup (batched)")
            for _part, _output in adaptive_batches(list(complaints[:requested]), size, generate, is_oom, recover):
                pass
            log.info("warmup finished; starting %s predictions", len(complaints))
        start = time.perf_counter()
        # Rebuild a validated prefix atomically before appending more results.
        prefix_tmp = tmp.with_name(tmp.name + ".rewrite")
        with prefix_tmp.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(prefix_tmp, tmp)
        with tmp.open("a", encoding="utf-8") as handle:
            initial_count = len(records)
            for part, outputs in adaptive_batches(list(complaints[initial_count:]), size, generate, is_oom, recover):
                for complaint, generation in zip(part, outputs):
                    parsed = parse_model_output(generation.raw)
                    record = {
                        "id": str(complaint["id"]), "method": method, "seed": seed,
                        "raw": generation.raw, "parsed": parsed.payload,
                        "schema_valid": parsed.schema_valid,
                        "valid_json": parsed.payload is not None and parsed.schema_valid,
                        "parse_error": parsed.error,
                        "latency_ms": round(generation.latency_ms, 3),
                        "batch_size": generation.batch_size,
                        "requested_batch_size": requested,
                        "amortized_latency_ms": round(generation.latency_ms / generation.batch_size, 3),
                        "prompt_tokens": generation.prompt_tokens,
                        "output_tokens": generation.output_tokens,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    records.append(record)
                    valid += int(record["valid_json"])
                    if reference:
                        score_sum += score_prediction(record, reference[record["id"]]).mean
                handle.flush()
                elapsed = max(1e-9, time.perf_counter()-start)
                throughput = (len(records)-initial_count)/elapsed
                live.record(step=len(records), total_steps=len(complaints),
                            progress=len(records)/max(1, len(complaints)),
                            valid_json_rate=valid/len(records), latency_ms=outputs[0].latency_ms,
                            batch_size=len(part), throughput_rps=throughput,
                            gpu_peak_mb=memory_stats().get("peak_allocated_mb"), **gpu_runtime_stats())
                if reference:
                    live.record(validation_prefix_accuracy=score_sum / len(records), validation_prefix_count=len(records))
                log.info("progress %d/%d | batch=%d | %.2f req/s | valid JSON %.1f%% | ETA %.0fs",
                         len(records),len(complaints),len(part),throughput,100*valid/len(records),
                         (len(complaints)-len(records))/max(throughput,1e-9))
                if stop_requested():
                    raise SystemExit(130)
        os.replace(tmp, out_path)
        live.finish()
        return records
    except BaseException:
        if stop_requested():
            live.record(status=3)
        else:
            live.finish(False)
        raise


def load_complaints(path: Path) -> list[dict]:
    from src.data.normalize import read_jsonl
    records = read_jsonl(path)
    log.info("loaded %s complaints from %s", len(records), path)
    return records
