"""Hybrid dense + MoE Gemma 3, built without touching ``Gemma3Model``'s own code path.

``MoEGemma3Model`` subclasses ``Gemma3Model``: it builds the dense model, swaps the chosen blocks for
``MoETransformerBlock`` and adds the router losses to the training loss. Everything else (embeddings,
masks, RoPE, ``hidden_states``, ``logits``, ``generate``) is inherited. ``build_model`` returns the
plain ``Gemma3Model`` when no MoE settings are given, so the default stays the dense model.

A model config may carry the settings itself, e.g. ``"moe": {"n_experts": 4, "top_k": 2,
"expert_hidden_dim": 1024, "layers": "every_other"}``; ``Gemma3Model`` ignores that key.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from architecture.gemma3 import Gemma3Model
from moe.block import MoETransformerBlock
from moe.config import MoEConfig
from moe.layer import MoEFeedForward


class MoEGemma3Model(Gemma3Model):
    """Gemma 3 with mixture-of-experts feed-forwards in some (or all) blocks.

    Attributes:
        moe_config: The MoE settings.
        moe_layer_indices: Indices of the blocks that use MoE.
    """

    def __init__(self, cfg: dict, moe: MoEConfig) -> None:
        """Builds the dense model, then replaces the chosen blocks.

        Args:
            cfg: Model config (as for ``Gemma3Model``).
            moe: MoE settings.
        """
        super().__init__(cfg)
        self.moe_config = moe
        self.moe_layer_indices = moe.layer_indices(cfg["n_layers"])
        for i in self.moe_layer_indices:
            self.blocks[i] = MoETransformerBlock(cfg, cfg["layer_types"][i], moe)

    def moe_feedforwards(self) -> list[MoEFeedForward]:
        """The MoE layers, in block order.

        Returns:
            One ``MoEFeedForward`` per MoE block.
        """
        return [self.blocks[i].ff for i in self.moe_layer_indices]

    def router_loss(self) -> torch.Tensor:
        """Weighted router losses of the last forward pass, averaged over the MoE layers.

        Averaging (rather than summing) keeps ``aux_loss_coef`` meaningful whatever the number of MoE
        layers.

        Returns:
            ``aux_loss_coef * mean(load-balancing) + z_loss_coef * mean(z-loss)``.

        Raises:
            RuntimeError: If called before a forward pass.
        """
        stats = [ff.last_stats for ff in self.moe_feedforwards()]
        if any(s is None for s in stats):
            raise RuntimeError("router_loss() needs a forward pass first")
        aux = torch.stack([s.aux_loss for s in stats]).mean()
        z = torch.stack([s.z_loss for s in stats]).mean()
        return self.moe_config.aux_loss_coef * aux + self.moe_config.z_loss_coef * z

    def expert_load(self) -> list[torch.Tensor]:
        """Per-layer expert load of the last forward pass.

        Returns:
            One ``(n_experts,)`` tensor of assignment fractions per MoE layer.
        """
        return [ff.last_stats.load for ff in self.moe_feedforwards() if ff.last_stats is not None]

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, *args,
                **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``Gemma3Model.forward``; with targets, the router losses are added to the cross-entropy.

        Args:
            input_ids: Token ids of shape ``(B, T)``.
            targets: Optional target ids of shape ``(B, T)``.
            *args: Passed on to ``Gemma3Model.forward``.
            **kwargs: Passed on to ``Gemma3Model.forward``.

        Returns:
            ``(logits, loss)``; ``loss`` is ``None`` without targets.
        """
        logits, loss = super().forward(input_ids, targets, *args, **kwargs)
        if loss is not None and (self.moe_config.aux_loss_coef or self.moe_config.z_loss_coef):
            loss = loss + self.router_loss().to(loss.dtype)
        return logits, loss


def build_model(cfg: dict, moe: MoEConfig | dict | None = None) -> Gemma3Model:
    """The dense ``Gemma3Model``, or the hybrid ``MoEGemma3Model`` when MoE settings are given.

    Args:
        cfg: Model config whose ``"dtype"`` is a ``torch.dtype``; its optional ``"moe"`` entry is used
            when ``moe`` is ``None``.
        moe: MoE settings (an ``MoEConfig`` or its dict form); ``None`` and no ``cfg["moe"]`` = dense.

    Returns:
        The model.
    """
    if moe is None:
        moe = cfg.get("moe")
    if moe is None:
        return Gemma3Model(cfg)
    return MoEGemma3Model(cfg, moe if isinstance(moe, MoEConfig) else MoEConfig.from_dict(moe))


@dataclass(frozen=True)
class ParamCount:
    """Parameter counts of a model.

    Attributes:
        total: Every parameter.
        active: Parameters used for one token (experts not chosen for it excluded).
    """

    total: int
    active: int


def _numel(module: nn.Module) -> int:
    """Number of parameters of a module."""
    return sum(p.numel() for p in module.parameters())


def count_parameters(model: nn.Module) -> ParamCount:
    """Total parameters, and the parameters one token passes through.

    In each MoE layer a token uses the router and ``top_k`` of the ``n_experts`` experts, so the other
    ``n_experts - top_k`` experts count towards ``total`` but not ``active``. Dense models have
    ``total == active``.

    Args:
        model: Any model; its ``MoEFeedForward`` modules are found by type.

    Returns:
        The counts.
    """
    total = _numel(model)
    idle = 0
    for module in model.modules():
        if isinstance(module, MoEFeedForward):
            per_expert = _numel(module.experts[0])
            idle += (module.n_experts - module.router.top_k) * per_expert
    return ParamCount(total=total, active=total - idle)
