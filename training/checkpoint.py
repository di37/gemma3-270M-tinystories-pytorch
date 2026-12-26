import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

from pathlib import Path

import torch

TRAINING_STATE_PATH = "data/models/training_state.pt"


def _rng_state():
    """Random-number state of every generator the loop draws batches from (CPU, CUDA, Apple GPU)."""
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
    }


def _set_rng_state(rng):
    if not rng:
        return
    torch.set_rng_state(rng["cpu"].cpu())
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    if rng.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(rng["mps"].cpu())


def save_training_state(path, model, optimizer, scheduler, scaler, epoch, best_val_loss,
                        train_loss_list, validation_loss_list):
    """Everything needed to continue a run exactly where it stopped (ADDED: resume).

    Written to a temporary file and renamed, so a crash or a full disk never leaves a
    half-written file in place of the last good one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "train_loss_list": [float(x) for x in train_loss_list],
        "validation_loss_list": [float(x) for x in validation_loss_list],
        "rng": _rng_state(),   # so the batches after a resume are the ones an uninterrupted run would draw
    }
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_training_state(path, model, optimizer, scheduler, scaler):
    """Restore a saved run into already-built objects. Returns None when there is nothing to resume.

    Call it after model.to(device), so the optimizer state lands on the same device as the weights.
    """
    path = Path(path)
    if not path.exists():
        return None
    device = next(model.parameters()).device
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    _set_rng_state(state.get("rng"))
    return {k: state[k] for k in ("epoch", "best_val_loss", "train_loss_list", "validation_loss_list")}
