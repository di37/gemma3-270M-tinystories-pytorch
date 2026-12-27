"""Auxiliary router losses and expert-load statistics.

Without help a router collapses: the experts it picks early get trained, so it picks them more.
The Switch Transformer load-balancing loss (Fedus et al., 2021) pushes towards a uniform split::

    f_i = fraction of the token -> expert assignments that went to expert i     (not differentiable)
    P_i = mean router probability of expert i over the tokens                   (differentiable)
    loss = n_experts * sum_i f_i * P_i          (1.0 when perfectly balanced, n_experts when collapsed)

The router z-loss (ST-MoE, Zoph et al., 2022) keeps the router logits small for numerical stability:
``mean(logsumexp(logits) ** 2)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def expert_load(indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Fraction of the token -> expert assignments each expert received.

    Args:
        indices: ``(N, top_k)`` chosen experts.
        n_experts: Number of experts.

    Returns:
        ``(n_experts,)`` float32 fractions summing to 1 (all zero for an empty batch).
    """
    counts = F.one_hot(indices.flatten(), n_experts).sum(dim=0).float()   # bincount lacks some backends
    return counts / counts.sum().clamp(min=1.0)


def load_balancing_loss(probs: torch.Tensor, indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Switch-style auxiliary loss ``n_experts * sum_i f_i * P_i``.

    Args:
        probs: ``(N, n_experts)`` router softmax over all experts.
        indices: ``(N, top_k)`` chosen experts.
        n_experts: Number of experts.

    Returns:
        A scalar; gradients flow through ``probs`` only.
    """
    fraction = expert_load(indices, n_experts).to(probs.dtype)
    mean_prob = probs.mean(dim=0)
    return n_experts * torch.sum(fraction * mean_prob)


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE z-loss: mean squared log-partition of the router logits.

    Args:
        logits: ``(N, n_experts)`` router logits.

    Returns:
        A scalar.
    """
    return torch.logsumexp(logits.float(), dim=-1).pow(2).mean()


def load_imbalance(load: torch.Tensor) -> float:
    """Busiest expert's share relative to a perfectly even split (1.0 = balanced).

    Args:
        load: ``(n_experts,)`` fractions from ``expert_load``.

    Returns:
        ``max(load) * n_experts``; ``n_experts`` means one expert got every token.
    """
    return float(load.max() * load.numel())
