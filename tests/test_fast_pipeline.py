# Test scheduling and inference batching behavior.
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from src.inference.batching import adaptive_batches
from scripts.scheduler import run_parallel_plan

@dataclass
class Stage:
    name: str
    module: str
    args: tuple
    outputs: tuple
    critical: bool = False

class TestFastPipeline(unittest.TestCase):
    def test_oom_retry_no_drops(self):
        recovered = []
        def generate(part):
            if len(part) > 3: raise RuntimeError("OOM")
            return [x*2 for x in part]
        result = list(adaptive_batches(list(range(13)), 8, generate, lambda e: str(e)=="OOM", recovered.append))
        self.assertEqual(recovered,[4,2])
        self.assertEqual([x for _,b in result for x in b], [x*2 for x in range(13)])
        self.assertTrue(all(len(a)==len(b) for a,b in result))

    def test_cpu_evaluation_overlaps_next_gpu_step(self):
        cpu_started = threading.Event()
        gpu_started = threading.Event()
        stages = [
            Stage("predict", "src.inference.run_adapter", (), ("pred.jsonl",)),
            Stage("evaluate", "src.evaluation.evaluate", ("--predictions","pred.jsonl"), ("score.json",)),
            Stage("train", "src.training.train_lora", (), ("model.json",)),
        ]
        def run(stage, **kwargs):
            if stage.name=="evaluate":
                cpu_started.set()
                assert gpu_started.wait(2), "GPU work failed to overlap evaluation"
            elif stage.name=="train":
                assert cpu_started.wait(2)
                gpu_started.set()
            return {"stage":stage.name,"status":"ok"}
        self.assertEqual([r["status"] for r in run_parallel_plan(stages, logs_dir=Path("."), force=False, run_stage=run)], ["ok"]*3)

    def test_failed_dependency_not_started(self):
        stages = [
            Stage("predict", "src.inference.run_adapter", (), ("pred.jsonl",)),
            Stage("evaluate", "src.evaluation.evaluate", ("--predictions","pred.jsonl"), ("score.json",)),
        ]
        calls=[]
        def run(stage, **kwargs):
            calls.append(stage.name)
            return {"stage":stage.name,"status":"failed"}
        results=run_parallel_plan(stages,logs_dir=Path("."),force=False,run_stage=run)
        self.assertEqual(calls,["predict"])
        self.assertEqual(results[1]["status"],"failed")

if __name__ == "__main__":
    unittest.main()
