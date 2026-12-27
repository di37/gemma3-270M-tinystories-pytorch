"""Seeded train / validation loss and perplexity of a language model on the pre-training token files.

The numbers come from pre-training's own ``LossEstimator`` over ``MemmapBatcher`` windows, so a
pre-trained checkpoint scores what ``02_pre_training.py`` logged for it (up to which random windows
are drawn), and an SFT / PPO / GRPO checkpoint shows how much story modelling it kept.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch.nn as nn

from core.runtime import Runtime, seed_everything
from training.batching import PROCESSED_DIR, MemmapBatcher
from training.loss import LossEstimator


def perplexity(loss: float) -> float:
    """``exp(loss)``, or infinity when that overflows.

    Args:
        loss: Mean next-token cross-entropy in nats.

    Returns:
        The perplexity.
    """
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class LossReport:
    """Mean losses over ``batches`` random windows of each split.

    Attributes:
        train_loss: Mean loss on ``train.bin``.
        val_loss: Mean loss on ``validation.bin``.
    """

    train_loss: float
    val_loss: float

    @property
    def train_perplexity(self) -> float:
        """``exp(train_loss)``."""
        return perplexity(self.train_loss)

    @property
    def val_perplexity(self) -> float:
        """``exp(val_loss)``."""
        return perplexity(self.val_loss)

    def to_dict(self) -> dict[str, float]:
        """The losses and perplexities, for JSON output.

        Returns:
            A new dict with ``train_loss``, ``val_loss``, ``train_perplexity`` and ``val_perplexity``.
        """
        return {**asdict(self), "train_perplexity": self.train_perplexity, "val_perplexity": self.val_perplexity}

    def lines(self) -> list[str]:
        """Human-readable result lines.

        Returns:
            ``["train loss <x> | perplexity <y>", "val   loss <x> | perplexity <y>"]``.
        """
        return [f"train loss {self.train_loss:.4f} | perplexity {self.train_perplexity:.2f}",
                f"val   loss {self.val_loss:.4f} | perplexity {self.val_perplexity:.2f}"]


def _check_inputs(model: nn.Module, batches: int, batch_size: int, block_size: int, batcher: MemmapBatcher) -> None:
    """Fails fast, before any forward pass, on arguments the estimator cannot use."""
    for name, value in (("batches", batches), ("batch_size", batch_size), ("block_size", block_size)):
        if value < 1:
            raise SystemExit(f"--{name} must be at least 1, got {value}")
    context = model.cfg["context_length"]
    if block_size > context:
        raise SystemExit(f"--block_size {block_size} exceeds the model's context_length {context}")
    for split in ("train", "val"):
        path = batcher.path(split)
        if not path.exists():
            raise SystemExit(f"{path} not found: run 01_data_preparation.py or pass --data_dir "
                             "(a directory with train.bin and validation.bin)")
        if len(np.memmap(path, dtype=np.uint16, mode="r")) <= block_size:
            raise SystemExit(f"{path} has fewer than block_size + 1 = {block_size + 1} tokens")


def evaluate_loss(model: nn.Module, runtime: Runtime, batches: int, batch_size: int, block_size: int,
                  data_dir: str | os.PathLike = PROCESSED_DIR, seed: int = 0) -> LossReport:
    """Mean train and validation loss over seeded random windows; the model is left in eval mode.

    Args:
        model: A ``Gemma3Model`` already on ``runtime.device``.
        runtime: Device and autocast settings.
        batches: Batches per split.
        batch_size: Windows per batch.
        block_size: Tokens per window (at most the model's ``context_length``).
        data_dir: Directory holding ``train.bin`` and ``validation.bin``.
        seed: Fixes which windows are drawn.

    Returns:
        The losses.

    Raises:
        SystemExit: If an argument is out of range or a token file is missing or too short.
    """
    batcher = MemmapBatcher(block_size=block_size, batch_size=batch_size, device=runtime.device,
                            device_type=runtime.device_type, data_dir=str(Path(data_dir)))
    _check_inputs(model, batches, batch_size, block_size, batcher)
    seed_everything(seed)
    losses = LossEstimator(batcher=batcher, eval_iters=batches, runtime=runtime).estimate_loss(model)
    model.eval()                                       # estimate_loss switches back to training mode
    return LossReport(train_loss=float(losses["train"]), val_loss=float(losses["val"]))
