# Read local environment settings and convert them into validated configuration values.
"""Local .env settings; no execution/interpolation, explicit environment wins."""
from __future__ import annotations
import os
from pathlib import Path
from src.experiment_context import PROJECT_ROOT

KEYS = {
    "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_WORKERS", "LLM_TIMEOUT_SECONDS",
    "LLM_RETRIES", "LLM_TEMPERATURE", "LLM_ALLOW_API_UPLOAD", "RAW_INCLUDE_HF", "RAW_INCLUDE_POSITIVE", "RAW_SEED", "DL_BATCH_SIZE",
    "DL_CPU_WORKERS", "DL_SHM_SIZE", "PYTORCH_CUDA_ALLOC_CONF",
    "HF_HUB_DOWNLOAD_TIMEOUT", "HF_HUB_ETAG_TIMEOUT", "PUID", "PGID",
    "GRAFANA_PASSWORD", "GRAFANA_PORT", "PROMETHEUS_PORT", "DEMO_PORT", "COMPOSE_PROJECT_NAME",
}

def load_env(path=None):
    path = Path(path) if path is not None else PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key,sep,value = line.partition("=")
        key=key.strip()
        if not sep:
            raise ValueError(f"{path.name}:{number}: expected KEY=value")
        if key not in KEYS:
            continue
        value=value.strip()
        if value.startswith(("'", '"')):
            if len(value)<2 or value[-1]!=value[0]:
                raise ValueError(f"{path.name}:{number}: unmatched quotes")
            value=value[1:-1]
        elif " #" in value:
            value=value.split(" #",1)[0].rstrip()
        os.environ.setdefault(key,value)

def env_int(key, default, minimum=1, maximum=None):
    value=int(os.getenv(key,str(default)))
    if value<minimum or (maximum is not None and value>maximum):
        raise ValueError(f"Invalid {key}: permitted range {minimum}..{maximum or 'unlimited'}")
    return value

def env_flag(key, default=False):
    value=os.getenv(key,str(default)).strip().lower()
    if value in ("1","true","yes","on"): return True
    if value in ("0","false","no","off"): return False
    raise ValueError(f"Invalid boolean: {key}")

def add_rules(path, rules):
    existing=path.read_text(encoding="utf-8") if path.exists() else ""
    missing=[r for r in rules if r not in existing.splitlines()]
    if missing:
        with path.open("a",encoding="utf-8") as f:
            f.write(("\n" if existing and not existing.endswith("\n") else "")+"\n".join(missing)+"\n")

def main():
    target=PROJECT_ROOT/".env"
    add_rules(PROJECT_ROOT/".gitignore",[".env",".env.*","!.env.example"])
    add_rules(PROJECT_ROOT/".dockerignore",[".env",".env.*"])
    if not target.exists():
        try:
            with target.open("x",encoding="utf-8") as f:
                os.chmod(target,0o600)
                f.write((PROJECT_ROOT/".env.example").read_text(encoding="utf-8"))
        except FileExistsError:
            pass
    os.chmod(target,0o600)
    print("Ready: .env (existing values preserved). Edit locally; never commit secrets.")

if __name__=="__main__":
    main()
