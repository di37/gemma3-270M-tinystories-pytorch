"""Resumable pre-training state (``data/models/training_state.pt``, FIXES.md section 6).

The file holds the model, optimizer, scheduler and GradScaler state dicts, the loop position, the loss
history and the random-number generators, so a resumed run draws the same batches an uninterrupted
run would have drawn.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from core.io import atomic_torch_save

TRAINING_STATE_FILE = "training_state.pt"
TRAINING_STATE_PATH = f"data/models/{TRAINING_STATE_FILE}"


@dataclass(frozen=True)
class TrainingState:
    """Where a pre-training run stands.

    Attributes:
        epoch: The last finished micro-batch.
        best_val_loss: Lowest validation loss so far (``inf`` before the first evaluation).
        train_loss_list: Train loss of every evaluation so far.
        validation_loss_list: Validation loss of every evaluation so far.
    """

    epoch: int
    best_val_loss: float
    train_loss_list: tuple[float, ...] = ()
    validation_loss_list: tuple[float, ...] = ()


def _rng_state() -> dict:
    """Random-number state of every generator the loop draws batches from (CPU, CUDA, Apple GPU)."""
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
    }


def _set_rng_state(rng: dict | None) -> None:
    """Restores what ``_rng_state`` saved (generators missing on this machine are skipped)."""
    if not rng:
        return
    torch.set_rng_state(rng["cpu"].cpu())
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    if rng.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(rng["mps"].cpu())


class TrainingCheckpoint:
    """Saves and restores everything needed to continue a run exactly where it stopped.

    Attributes:
        path: The state file.
    """

    def __init__(self, path: str | os.PathLike = TRAINING_STATE_PATH) -> None:
        """Initialises the checkpoint.

        Args:
            path: The state file.
        """
        self.path = Path(path)

    def exists(self) -> bool:
        """Checks for a saved state to resume from.

        Returns:
            ``True`` if the state file exists.
        """
        return self.path.exists()

    def save(self, model: nn.Module, optimizer: Optimizer, scheduler: LRScheduler, scaler: torch.amp.GradScaler,
             state: TrainingState) -> None:
        """Writes the state atomically (temporary file, then rename).

        Args:
            model: The model being trained.
            optimizer: Its optimizer.
            scheduler: Its learning-rate scheduler.
            scaler: Its ``GradScaler``.
            state: Loop position and loss history.
        """
        atomic_torch_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": int(state.epoch),
            "best_val_loss": float(state.best_val_loss),
            "train_loss_list": [float(x) for x in state.train_loss_list],
            "validation_loss_list": [float(x) for x in state.validation_loss_list],
            "rng": _rng_state(),   # so the batches after a resume are the ones an uninterrupted run would draw
        }, self.path)

    def load(self, model: nn.Module, optimizer: Optimizer, scheduler: LRScheduler,
             scaler: torch.amp.GradScaler) -> TrainingState | None:
        """Restores a saved run into already-built objects.

        Call it after ``model.to(device)``, so the optimizer state lands on the weights' device.

        Args:
            model: The model to load into.
            optimizer: The optimizer to load into.
            scheduler: The scheduler to load into.
            scaler: The ``GradScaler`` to load into.

        Returns:
            The saved ``TrainingState``, or ``None`` when there is nothing to resume.
        """
        if not self.exists():
            return None
        device = next(model.parameters()).device
        saved = torch.load(self.path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        _set_rng_state(saved.get("rng"))
        return TrainingState(epoch=saved["epoch"], best_val_loss=saved["best_val_loss"],
                             train_loss_list=tuple(saved["train_loss_list"]),
                             validation_loss_list=tuple(saved["validation_loss_list"]))
