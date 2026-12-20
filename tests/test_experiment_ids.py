# Test experiment directory isolation and identifier rules.
import json
import tempfile
import unittest
from pathlib import Path
from src.experiment_context import create_experiment, validate_id, list_experiments, update_metadata
from src.inference.resume import read_prefix
from src.training.checkpoints import latest_checkpoint
from monitoring.exporter import render

class ExperimentTests(unittest.TestCase):
    def test_independent_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"configs").mkdir()
            (root/"data").mkdir()
            (root/"configs/model.yaml").write_text("version: 1")
            (root/"data/train.jsonl").write_text("old")
            a=create_experiment("alpha",project=root)
            (root/"configs/model.yaml").write_text("version: 2")
            b=create_experiment("beta",project=root)
            self.assertEqual((a/"configs/model.yaml").read_text(),"version: 1")
            self.assertEqual((b/"configs/model.yaml").read_text(),"version: 2")
            update_metadata(a,status="paused")
            self.assertEqual([x["id"] for x in list_experiments(root)],["legacy","alpha","beta"])
            self.assertIn('experiment="alpha"',render(root))
            with self.assertRaises(FileExistsError):
                create_experiment("alpha",project=root)
            with self.assertRaises(ValueError):
                validate_id("../unsafe")
    def test_partial_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"output.partial"
            row={"id":"1","method":"lora","seed":42,"requested_batch_size":32,"valid_json":True}
            path.write_text(json.dumps(row)+"\n"+'{"bad":')
            self.assertEqual(read_prefix(path,[{"id":"1"},{"id":"2"}],"lora",42,32),[row])
            self.assertEqual(read_prefix(path,[{"id":"1"}],"lora",42,16),[])
    def test_valid_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            good=root/"checkpoint-25"; good.mkdir()
            for name in ("trainer_state.json","optimizer.pt","scheduler.pt","adapter_model.safetensors"):
                (good/name).write_text(json.dumps({"global_step":25}) if name=="trainer_state.json" else "mock")
            (root/"checkpoint-50").mkdir()
            self.assertEqual(latest_checkpoint(root),good)
if __name__=="__main__":
    unittest.main()
