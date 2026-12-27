"""Averaged train / validation loss for the periodic evaluations of pre-training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from core.runtime import Runtime
from training.batching import MemmapBatcher

EVAL_SPLITS = ("train", "val")


@dataclass(frozen=True)
class LossEstimator:
    """Mean loss over ``eval_iters`` random batches of each split.

    Attributes:
        batcher: Where the batches come from.
        eval_iters: Batches per split.
        runtime: Supplies the autocast context of the forward passes.
    """

    batcher: MemmapBatcher
    eval_iters: int
    runtime: Runtime

    def estimate_loss(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Evaluates the model without gradients, then puts it back in training mode.

        Args:
            model: A model whose ``forward(x, y)`` returns ``(logits, loss)``.

        Returns:
            ``{"train": mean loss, "val": mean loss}`` as 0-d tensors.
        """
        out = {}
        model.eval()
        with torch.inference_mode():
            for split in EVAL_SPLITS:
                losses = torch.zeros(self.eval_iters)
                for k in range(self.eval_iters):
                    X, Y = self.batcher.get_batch(split)
                    with self.runtime.autocast():
                        logits, loss = model(X, Y)
                    losses[k] = loss.item()
                out[split] = losses.mean()
        model.train()
        return out
