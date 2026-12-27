"""Measuring a mixture-of-experts model during training: cross-entropy alone, expert load, router losses.

Used by ``train_moe.py`` (MoE chapter). ``MoEGemma3Model.forward`` adds the router losses to the
cross-entropy, which is right for training but would make its logged losses look worse than the dense
model's. ``CrossEntropyEstimator`` evaluates the plain cross-entropy instead, exactly what Chapter 4's
log records. ``LoadMeter`` listens to every MoE layer (forward hooks) and averages what each one routed.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from architecture.gemma3 import Gemma3Model
from moe import MoEFeedForward, load_imbalance
from training.loss import LossEstimator


class CrossEntropyOnly(nn.Module):
    """A view of a ``Gemma3Model`` (or subclass) whose loss is the plain next-token cross-entropy.

    Attributes:
        model: The wrapped model.
    """

    def __init__(self, model: Gemma3Model) -> None:
        """Wraps the model (no copy).

        Args:
            model: A ``Gemma3Model`` or ``MoEGemma3Model``.
        """
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``Gemma3Model.forward``, skipping any subclass that adds router losses.

        Args:
            input_ids: Token ids ``(B, T)``.
            targets: Target ids ``(B, T)`` or ``None``.

        Returns:
            ``(logits, cross-entropy or None)``.
        """
        return Gemma3Model.forward(self.model, input_ids, targets)


class CrossEntropyEstimator(LossEstimator):
    """Chapter 4's ``LossEstimator`` (same batches, same count) on the cross-entropy only."""

    def estimate_loss(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Mean cross-entropy over ``eval_iters`` batches of each split.

        Args:
            model: The model being trained.

        Returns:
            ``{"train": mean loss, "val": mean loss}``.
        """
        return super().estimate_loss(CrossEntropyOnly(model))


class LoadMeter:
    """Sums the expert load and router losses of every MoE layer over the forward passes since ``reset``.

    Attributes:
        layers: The model's ``MoEFeedForward`` modules, in block order.
        sums: Per layer, ``[load (n_experts,), aux loss, z-loss]`` summed over forward passes.
        passes: Forward passes since the last ``reset``.
    """

    def __init__(self, model: nn.Module) -> None:
        """Attaches a forward hook to every MoE layer of ``model``.

        Args:
            model: Any model; a dense one has no MoE layers and reports nothing.
        """
        self.layers = [m for m in model.modules() if isinstance(m, MoEFeedForward)]
        self.sums: list[list[torch.Tensor]] = []
        self.passes = 0
        for index, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(index))
        self.reset()

    def _hook(self, index: int):
        """A forward hook that adds layer ``index``'s ``last_stats`` to the sums."""
        def hook(module: MoEFeedForward, inputs: tuple, output: torch.Tensor) -> None:
            """Adds the layer's ``last_stats``.

            Args:
                module: The MoE layer that just ran.
                inputs: Its inputs (unused).
                output: Its output (unused).
            """
            stats = module.last_stats
            total = self.sums[index]
            self.sums[index] = [total[0] + stats.load, total[1] + stats.aux_loss.detach(),
                                total[2] + stats.z_loss.detach()]
            if index == 0:
                self.passes += 1
        return hook

    def reset(self) -> None:
        """Starts a new measurement."""
        self.sums = [[torch.zeros(m.n_experts), torch.zeros(()), torch.zeros(())] for m in self.layers]
        self.passes = 0

    def summary(self) -> dict:
        """The averages since ``reset``.

        Returns:
            ``{"load": per-layer fractions, "imbalance": per-layer max load x n_experts,
            "aux_loss": mean load-balancing loss, "z_loss": mean router z-loss}`` (empty for a dense model).
        """
        if not self.layers or self.passes == 0:
            return {}
        loads = [(s[0] / self.passes).cpu() for s in self.sums]
        return {"load": [[round(x, 4) for x in load.tolist()] for load in loads],
                "imbalance": [round(load_imbalance(load), 3) for load in loads],
                "aux_loss": float(sum(s[1] for s in self.sums) / (self.passes * len(self.layers))),
                "z_loss": float(sum(s[2] for s in self.sums) / (self.passes * len(self.layers)))}
