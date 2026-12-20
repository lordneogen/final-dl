# Serve the local demonstration, discover adapters and handle live inference requests.
"""Local browser inference, using the same production pipeline as demo/inference.py."""
from __future__ import annotations

import gc
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.experiment_context import run_root, current_id

ROOT = run_root()
STATIC = Path(__file__).resolve().parent
LOCK = threading.Lock()
FIELDS = ("product", "problem_type", "customer_request", "language")


# Discover model choices from the active run and available adapter artifacts.
def available_models(root=ROOT):
    items = [{"id": "prompting", "method": "prompting", "label": "Few-shot · base model"}]
    for method in ("lora", "qlora"):
        for path in sorted((root / "models" / method).glob("rank*-seed*")):
            if not path.is_dir() or not re.fullmatch(r"rank\d+-seed\d+", path.name):
                continue
            if not (path / "adapter_config.json").is_file():
                continue
            if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
                continue
            if not (path / "train_result.json").is_file():
                continue
            try:
                result = json.loads((path / "train_result.json").read_text())
            except (OSError, ValueError):
                continue
            items.append({"id": f"{method}/{path.name}", "method": method,
                          "label": f"{method.upper()} · {path.name}",
                          "rank": result.get("rank"), "seed": result.get("seed")})
    return items


# Select saved validation cases where all four predicted fields already matched the reference.
def verified_cases(model_id, root=ROOT, per_language=3):
    """Selected validation examples with four matching fields in saved predictions."""
    if model_id == "prompting":
        predictions = root / "predictions/prompting/validation.jsonl"
    else:
        match = re.fullmatch(r"(lora|qlora)/rank(\d+)-seed(\d+)", model_id)
        if not match:
            return []
        method, rank, seed = match.groups()
        predictions = root / "predictions" / method / f"r{rank}-seed{seed}-validation.jsonl"
    validation = root / "data/processed/validation.jsonl"
    if not predictions.is_file() or not validation.is_file():
        return []
    def records(path):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    labels = {str(row["id"]): row for row in records(validation)}
    grouped = {lang: [] for lang in ("ru", "kk", "mixed")}
    for pred in records(predictions):
        label = labels.get(str(pred.get("id")))
        parsed = pred.get("parsed")
        if not label or pred.get("schema_valid") is not True or not isinstance(parsed, dict):
            continue
        if not all(field in label and parsed.get(field) == label[field] for field in FIELDS):
            continue
        if not isinstance(label.get("text"), str) or not label["text"].strip():
            continue
        lang = label.get("language")
        if lang not in grouped or len(grouped[lang]) >= per_language:
            continue
        grouped[lang].append({"id": str(label["id"]), "text": label["text"],
                              "expected": {field: label[field] for field in FIELDS}})
    return [case for cases in grouped.values() for case in cases]


# Validate a request, load the selected model and score any user-provided reference fields.
def run_inference(data):
    from src.config import taxonomy
    from src.pipeline import analyze, validate_input
    text = validate_input(data.get("text") if isinstance(data.get("text"), str) else "")
    selected = next((m for m in available_models() if m["id"] == data.get("model")), None)
    if not selected:
        raise ValueError("Model is not available. Train an adapter or select Few-shot.")
    expected = data.get("expected") or {}
    if not isinstance(expected, dict) or any(k not in FIELDS or v not in taxonomy().allowed(k) for k,v in expected.items()):
        raise ValueError("Invalid reference labels")
    if not LOCK.acquire(blocking=False):
        raise RuntimeError("Inference is already running; try again after it finishes.")
    model = tokenizer = None
    try:
        import torch
        from src.inference.generate import attach_adapter, load_model, generate_json
        from src.prompting.prompt_template import build_messages, load_examples
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in demo container")
        started = time.perf_counter()
        method = selected["method"]
        model, tokenizer = load_model(method)
        if method != "prompting":
            model = attach_adapter(model, str(ROOT / "models" / selected["id"]))
        model.eval()
        load_ms = (time.perf_counter() - started) * 1000
        examples = load_examples(5) if method == "prompting" else None
        generated = None
        def generate(complaint):
            nonlocal generated
            generated = generate_json(model, tokenizer, build_messages(complaint, examples=examples))
            return generated.raw
        result = analyze(text, generate).to_dict()
        result["latency_ms"] = generated.latency_ms
        scores = {k: int(result["schema_valid"] and result.get(k) == v) for k,v in expected.items()}
        return {"model": selected, "result": result, "raw": generated.raw,
                "load_ms": load_ms, "prompt_tokens": generated.prompt_tokens,
                "output_tokens": generated.output_tokens, "field_scores": scores,
                "reference_accuracy": sum(scores.values())/len(scores) if scores else None}
    finally:
        del model, tokenizer
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            LOCK.release()


class Handler(BaseHTTPRequestHandler):
    def send(self, data, status=200, content_type="application/json; charset=utf-8"):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send((STATIC / "index.html").read_bytes(), content_type="text/html; charset=utf-8")
        elif self.path == "/api/models":
            from src.config import taxonomy
            models = available_models()
            for model in models:
                model["verified_cases"] = verified_cases(model["id"])
            self.send({"experiment_id": current_id(), "models": models, "taxonomy": {f: taxonomy().allowed(f) for f in FIELDS}})
        else:
            self.send({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/api/analyze":
            self.send({"error": "Not found"}, 404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 30000:
                raise ValueError("Invalid request length")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            self.send(run_inference(data))
        except Exception as exc:
            self.send({"error": f"{type(exc).__name__}: {exc}"}, 400)

if __name__ == "__main__":
    print("Demo listening on port 8080", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
