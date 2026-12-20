# Test the live metrics and monitoring interface.
import json
import tempfile
import unittest
from pathlib import Path
from src.live_metrics import LiveRun
from monitoring.exporter import render
from web.server import available_models


class MonitoringTests(unittest.TestCase):
    def test_training_and_completed_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "logs/live"
            r = LiveRun("training", "lora", 8, 42, directory=directory)
            r.record(loss=0.7, step=10, progress=0.25)
            r.record(eval_loss=0.6)
            r.finish()
            text = render(root)
            self.assertIn("dl_loss{", text)
            self.assertIn(" 0.7\n", text)
            self.assertIn("dl_eval_loss{", text)
            self.assertEqual(len(list(directory.glob("*.jsonl"))), 1)
            results = root / "experiments/results"
            results.mkdir(parents=True)
            (results / "test.json").write_text(json.dumps({"run_id":"abc", "method":"lora", "rank":8, "seed":42, "split":"validation", "exact_match_accuracy":0.75,"field_accuracy":{"product":0.9}}))
            self.assertIn("dl_eval_exact_match_accuracy{", render(root))
            self.assertIn("dl_eval_field_accuracy{", render(root))

    def test_only_complete_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "models/lora/rank8-seed42"
            path.mkdir(parents=True)
            self.assertEqual(len(available_models(root)),1)
            for file in ["adapter_config.json", "adapter_model.safetensors", "train_result.json"]:
                (path / file).write_text("{}")
            self.assertEqual(available_models(root)[1]["id"], "lora/rank8-seed42")

if __name__ == "__main__":
    unittest.main()
