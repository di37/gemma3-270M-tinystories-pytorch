"""Mixture of experts for Gemma 3: an optional, self-contained extension of the dense model.

Modules:
    config: ``MoEConfig`` (experts, top-k, which layers, auxiliary-loss weights).
    router: ``TopKRouter``, top-k gating with a softmax over the selected experts.
    losses: Switch load-balancing loss, router z-loss, expert-load statistics.
    layer: ``MoEFeedForward``, routed experts with the repository's gated-GELU shape.
    block: ``MoETransformerBlock``, a ``TransformerBlock`` with an MoE feed-forward.
    model: ``MoEGemma3Model`` (hybrid dense + MoE), ``build_model`` and ``count_parameters``.

The package depends on ``block/`` and ``architecture/`` but nothing there depends on it: the dense
model's code path is unchanged, and ``build_model(cfg)`` without MoE settings returns ``Gemma3Model``.
"""

from moe.block import MoETransformerBlock
from moe.config import MoEConfig
from moe.layer import MoEFeedForward, MoEStats
from moe.losses import expert_load, load_balancing_loss, load_imbalance, router_z_loss
from moe.model import MoEGemma3Model, ParamCount, build_model, count_parameters
from moe.router import RouterOutput, TopKRouter

__all__ = [
    "MoEConfig",
    "MoEFeedForward",
    "MoEGemma3Model",
    "MoEStats",
    "MoETransformerBlock",
    "ParamCount",
    "RouterOutput",
    "TopKRouter",
    "build_model",
    "count_parameters",
    "expert_load",
    "load_balancing_loss",
    "load_imbalance",
    "router_z_loss",
]
