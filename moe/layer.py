"""``MoEFeedForward``: a drop-in replacement for the dense ``FeedForward`` with several experts.

::

    x (B, T, D) -> flatten (N, D) -> router -> for each expert e: its tokens -> FeedForward_e
                -> weighted sum of each token's top_k expert outputs -> (B, T, D)

Every expert has the repository's gated-GELU shape (``block.feedforward.FeedForward``). There is no
capacity limit: no token is ever dropped, which keeps the layer exact (``n_experts = 1`` reproduces
the dense layer) at the cost of uneven per-expert batch sizes. The auxiliary losses and the expert
load of the last forward pass are kept in ``last_stats`` so the model can add them to its loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from block.feedforward import FeedForward
from moe.config import MoEConfig
from moe.losses import expert_load, load_balancing_loss, router_z_loss
from moe.router import RouterOutput, TopKRouter


@dataclass(frozen=True)
class MoEStats:
    """Router statistics of one forward pass.

    Attributes:
        aux_loss: Switch load-balancing loss (differentiable).
        z_loss: Router z-loss (differentiable).
        load: ``(n_experts,)`` fraction of assignments per expert (detached).
    """

    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    load: torch.Tensor


class MoEFeedForward(nn.Module):
    """Top-k routed mixture of gated-GELU experts.

    Attributes:
        router: The ``TopKRouter``.
        experts: ``n_experts`` ``FeedForward`` modules.
        n_experts: Number of experts.
        last_stats: ``MoEStats`` of the most recent forward pass (``None`` before the first).
    """

    def __init__(self, cfg: dict, moe: MoEConfig) -> None:
        """Builds the router and the experts.

        Args:
            cfg: Model config (``emb_dim``, ``hidden_dim``, ``dtype``).
            moe: MoE settings (``n_experts``, ``top_k``, ``expert_hidden_dim``).
        """
        super().__init__()
        self.n_experts = moe.n_experts
        self.router = TopKRouter(cfg["emb_dim"], moe.n_experts, moe.top_k, cfg["dtype"])
        expert_cfg = moe.expert_config(cfg)
        self.experts = nn.ModuleList([FeedForward(expert_cfg) for _ in range(moe.n_experts)])
        self.last_stats: MoEStats | None = None

    def _dispatch(self, flat: torch.Tensor, route: RouterOutput) -> torch.Tensor:
        """Runs each expert on its tokens and sums the weighted outputs per token.

        Args:
            flat: ``(N, D)`` hidden states.
            route: The router's decision for these tokens.

        Returns:
            ``(N, D)`` mixture outputs.
        """
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = torch.nonzero(route.indices == e, as_tuple=True)
            if token_idx.numel() == 0:
                continue
            weight = route.weights[token_idx, slot].unsqueeze(-1)
            y = expert(flat[token_idx]) * weight.to(flat.dtype)
            out = out.index_add(0, token_idx, y.to(out.dtype))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Routes, mixes and records the router statistics in ``last_stats``.

        Args:
            x: Hidden states of shape ``(B, T, emb_dim)``.

        Returns:
            Tensor of shape ``(B, T, emb_dim)``.
        """
        flat = x.reshape(-1, x.size(-1))
        route = self.router(flat)
        out = self._dispatch(flat, route)
        self.last_stats = MoEStats(
            aux_loss=load_balancing_loss(route.probs, route.indices, self.n_experts),
            z_loss=router_z_loss(route.logits),
            load=expert_load(route.indices, self.n_experts).detach(),
        )
        return out.reshape(x.shape)
