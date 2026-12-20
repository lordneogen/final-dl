# Locate a usable saved training checkpoint for continuation.
from pathlib import Path
import json

def latest_checkpoint(model_out):
    """Only accept checkpoints containing adapter, trainer state, optimizer and scheduler."""
    checkpoints=[]
    for path in Path(model_out).glob("checkpoint-*"):
        try:
            step=int(path.name.rsplit("-",1)[1])
        except ValueError:
            continue
        try:
            state=json.loads((path/"trainer_state.json").read_text())
            if int(state.get("global_step",-1))!=step:
                continue
            if all((path/name).stat().st_size>0 for name in ("optimizer.pt","scheduler.pt")) and any(
                (path/name).is_file() and (path/name).stat().st_size>0 for name in ("adapter_model.safetensors","adapter_model.bin")
            ):
                checkpoints.append((step,path))
        except (OSError,ValueError,TypeError):
            continue
    return max(checkpoints,default=(0,None))[1]
