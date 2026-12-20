# Schedule GPU stages sequentially while independent CPU evaluations run in a worker pool.
from concurrent.futures import ThreadPoolExecutor
import os


# Track artifact dependencies before launching independent CPU tasks alongside serialized GPU work.
def run_parallel_plan(stages, *, logs_dir, force, run_stage, stop_requested=lambda: False):
    """Keep one GPU process active while independent evaluation jobs use CPU cores."""
    results = {}
    pending = {}
    producers = {name: stage.name for stage in stages for name in stage.outputs}
    with ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("DL_CPU_WORKERS", "3")))) as cpu:
        for stage in stages:
            if stop_requested():
                break
            # Determine whether the stage consumes artifacts produced by an earlier stage.
            dependencies = set()
            for flag in ("--input", "--predictions", "--labels", "--baseline", "--adapter-dir"):
                if flag in stage.args:
                    target = stage.args[stage.args.index(flag)+1]
                    if flag == "--adapter-dir":
                        target = target.rstrip("/") + "/train_result.json"
                    if target in producers and producers[target] != stage.name:
                        dependencies.add(producers[target])
            # Wait for required CPU jobs before consuming their outputs.
            for dependency in dependencies:
                if dependency in pending:
                    results[dependency] = pending.pop(dependency).result()
            if any(results.get(d, {}).get("status") == "failed" for d in dependencies):
                results[stage.name] = {"stage": stage.name, "status": "failed", "seconds": 0,
                                       "error":"dependency failed"}
                continue
            # Only noncritical evaluation stages are dispatched to the CPU worker pool.
            if stage.module.startswith("src.evaluation.") and not stage.critical:
                pending[stage.name] = cpu.submit(run_stage, stage, logs_dir=logs_dir, force=force)
            else:
                results[stage.name] = run_stage(stage, logs_dir=logs_dir, force=force)
                if stage.critical and results[stage.name]["status"] == "failed":
                    break
        for name, future in pending.items():
            results[name] = future.result()
    return [results[s.name] for s in stages if s.name in results]

