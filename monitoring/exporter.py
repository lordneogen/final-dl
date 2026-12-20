# Expose recorded experiment metrics in Prometheus format for Grafana.
"""Read atomic telemetry snapshots and completed evaluation JSON; serve Prometheus."""
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

def escape(value):
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

def sample(name, value, labels):
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        return ""
    tags = ",".join(f'{k}="{escape(v)}"' for k, v in labels.items())
    return f"dl_{name}{{{tags}}} {value}\n"

def render_experiment(root, experiment, cutoff=0):
    lines = []
    def fresh(path):
        try: return path.stat().st_mtime > cutoff
        except OSError: return False
    for path in sorted((root / "logs/live").glob("*.json")):
        if not fresh(path): continue
        row = read(path)
        tags = {**row.get("labels", {}), "experiment": experiment}
        for key, value in row.get("metrics", {}).items():
            if key.replace("_", "").isalnum():
                lines.append(sample(key, value, tags))
        lines.append(sample("last_update_seconds", row.get("timestamp"), tags))
    for path in sorted((root / "experiments/results").glob("*.json")):
        if not fresh(path): continue
        row = read(path)
        if not row.get("run_id") or not row.get("split"):
            continue
        labels = {k: row.get(k) or (0 if k in ("rank", "seed") else "unknown")
                  for k in ("method", "rank", "seed", "split")}
        labels["run"] = row["run_id"]
        labels["experiment"] = experiment
        for key in ("exact_match_accuracy", "valid_json_rate", "schema_valid_rate", "count", "hallucination_signal_rate"):
            lines.append(sample("eval_" + key, row.get(key), labels))
        for field, value in row.get("field_accuracy", {}).items():
            lines.append(sample("eval_field_accuracy", value, {**labels, "field": field}))
        for lang, data in row.get("by_language", {}).items():
            lines.append(sample("eval_language_accuracy", data.get("exact_match_accuracy"), {**labels, "language": lang}))
        for key in ("mean_ms", "p95_ms", "median_ms"):
            lines.append(sample("eval_latency_" + key, row.get("latency", {}).get(key), labels))
        ci = row.get("paired_bootstrap_vs_baseline", {})
        for key in ("mean_difference","ci_low","ci_high"):
            lines.append(sample("eval_bootstrap_"+key, ci.get(key), labels))
        lines.append(sample("eval_hallucination_rate", (row.get("hallucination") or {}).get("hallucination_rate"), labels))
    for path in sorted((root/"models").glob("*/*/train_result.json")):
        if not fresh(path): continue
        row=read(path)
        labels={"experiment":experiment,"method":row.get("method","unknown"),
                "rank":row.get("rank",0),"seed":row.get("seed",0),"run":path.parent.name}
        for key in ("training_time_s","peak_train_memory_mb","trainable_parameters"):
            lines.append(sample("result_"+key,row.get(key),labels))
    return "".join(lines)

def render(root=ROOT):
    cutoff=read(root/"monitoring"/".reset.json").get("cutoff",0)

    output = ["dl_exporter_up 1\n", sample("experiment_info",1,{"experiment":"legacy"}), render_experiment(root,"legacy",cutoff)]
    for directory in sorted((root/"runs").glob("*")):
        if directory.is_dir() and not directory.name.startswith(".") and (directory/"experiment.json").is_file():
            output.append(sample("experiment_info",1,{"experiment":directory.name}))
            output.append(render_experiment(directory,directory.name,cutoff))
    return "".join(output)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 9100), Handler).serve_forever()
