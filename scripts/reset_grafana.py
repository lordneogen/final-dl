# Reset monitoring history through the project reset workflow.
"""Reset monitoring view without touching model artifacts or experiment data."""
import argparse
import os
import subprocess
import time
from src.experiment_context import PROJECT_ROOT, atomic_json
from scripts.env_config import load_env

def call(*args, capture=False):
    return subprocess.run(args, cwd=PROJECT_ROOT, check=True, text=True, capture_output=capture)

def main():
    load_env()
    p=argparse.ArgumentParser()
    p.add_argument("--purge-history",action="store_true",help="Delete only Prometheus time-series volume")
    p.add_argument("--yes",action="store_true")
    args=p.parse_args()
    if not args.yes:
        p.error("Pass --yes to reset the monitoring view; add --purge-history to remove historic charts")
    atomic_json(PROJECT_ROOT/"monitoring"/".reset.json", {"cutoff":time.time()})
    if args.purge_history:
        project=os.getenv("COMPOSE_PROJECT_NAME","final-dl")
        volume=project+"_prometheus_data"
        # Verify the exact Compose volume identity before deleting anything.
        result=call("docker","volume","ls","--filter",f"label=com.docker.compose.project={project}",
                    "--filter","label=com.docker.compose.volume=prometheus_data","--format","{{.Name}}",capture=True)
        candidates=result.stdout.splitlines()
        if candidates and candidates != [volume]:
            raise SystemExit("Unexpected Prometheus volume mapping; no volume deleted")
        call("docker","compose","stop","prometheus")
        call("docker","compose","rm","-f","prometheus")
        if candidates: call("docker","volume","rm",volume)
    call("docker","compose","up","-d","--force-recreate","metrics","prometheus","grafana")
    print("Monitoring reset. Models, logs, predictions, runs and Grafana configuration are preserved.")
if __name__=="__main__":
    main()
