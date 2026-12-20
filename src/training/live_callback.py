# Report Trainer state to monitoring and request periodic or stop-time checkpoints.
from transformers import TrainerCallback
import torch


class LiveTrainingCallback(TrainerCallback):
    def __init__(self, run, tokenizer=None, validation=()):
        self.run = run
        self.tokenizer = tokenizer
        self.validation = list(validation)
        from src.config import load
        self.checkpoint_interval = int(load("training").get("checkpoint_every_steps", 25))

    def on_step_end(self, args, state, control, **kwargs):
        from src.stop_control import requested
        # In addition to the configured epoch checkpoint, retain an optimizer checkpoint.
        interval = self.checkpoint_interval
        if interval > 0 and state.global_step % interval == 0:
            control.should_save = True
        if requested():
            control.should_save = True
            control.should_training_stop = True
            control.should_evaluate = False
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero:
            return
        metrics = dict(logs or {})
        metrics.update(step=state.global_step, total_steps=state.max_steps,
                       epoch=state.epoch, progress=state.global_step / max(1, state.max_steps))
        if torch.cuda.is_available():
            metrics.update(gpu_allocated_mb=torch.cuda.memory_allocated() / 1024**2,
                           gpu_reserved_mb=torch.cuda.memory_reserved() / 1024**2,
                           gpu_peak_mb=torch.cuda.max_memory_allocated() / 1024**2)
        from src.inference.generate import gpu_runtime_stats
        metrics.update(gpu_runtime_stats())
        self.run.record(**metrics)

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        """Optional small fixed validation-only generation audit; not an official test score."""
        from src.stop_control import requested
        if requested() or not state.is_world_process_zero or not self.validation or model is None:
            return
        from src.inference.generate import generate_batch
        from src.inference.json_parser import parse_model_output
        from src.prompting.prompt_template import build_messages
        from src.evaluation.metrics import score_prediction
        from src.log import get_logger
        was_training = model.training
        cache = model.config.use_cache
        try:
            model.eval()
            model.config.use_cache = True
            scores = []
            valid = 0
            for start in range(0, len(self.validation), 4):
                rows = self.validation[start:start+4]
                outputs = generate_batch(model, self.tokenizer, [build_messages(row["text"]) for row in rows])
                for row, output in zip(rows, outputs):
                    parsed = parse_model_output(output.raw)
                    prediction = {"parsed": parsed.payload, "schema_valid": parsed.schema_valid,
                                  "valid_json": parsed.schema_valid}
                    scores.append(score_prediction(prediction, row).mean)
                    valid += int(parsed.schema_valid)
            self.run.record(validation_sample_accuracy=sum(scores)/len(scores),
                            validation_sample_valid_json=valid/len(scores),
                            validation_sample_count=len(scores))
        except Exception as exc:
            get_logger("live").warning("Optional validation sample failed: %s", exc)
        finally:
            model.config.use_cache = cache
            model.train(was_training)
