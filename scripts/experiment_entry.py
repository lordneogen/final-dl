# Container entry point: initialize the selected experiment and launch the requested workflow.
"""Docker entry for an isolated experiment or original legacy project."""
from __future__ import annotations
import os
import subprocess
import sys
import signal
import fcntl
from src.experiment_context import current_id, run_root, PROJECT_ROOT, update_metadata

def main():
    eid=current_id()
    root=run_root(eid)
    if eid != "legacy" and not (root/"experiment.json").is_file():
        raise SystemExit(f"Unknown experiment {eid}. Run python -m scripts.experimentctl new --id {eid}")
    root.mkdir(parents=True, exist_ok=True)

    lock_path=PROJECT_ROOT / ".cache" / "experiment-gpu.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another training experiment holds the GPU lock. Stop it first.")
        update_metadata(root, experiment_id=eid,status="running")
        command=[sys.executable,"-m","scripts.run_all",*sys.argv[1:]]
        env={**os.environ,"PYTHONPATH":str(PROJECT_ROOT)}
        child=subprocess.Popen(command,cwd=root,env=env)
        stopping=False
        def stop(sig, frame):
            nonlocal stopping
            stopping=True
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        rc=child.wait()
        update_metadata(root,status="paused" if stopping or rc in (130,-15,-2) else ("completed" if rc==0 else "failed"),exit_code=rc)
        return rc

if __name__=="__main__":
    raise SystemExit(main())
