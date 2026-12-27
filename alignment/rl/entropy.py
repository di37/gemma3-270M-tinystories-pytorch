"""Entropy bonus for PPO and GRPO: reward the policy for keeping its next-token distribution spread out.

RL fine-tuning tends to sharpen the policy until it writes the same few stories (entropy collapse).
Subtracting ``entropy_coef * H`` from the loss, with ``H = -sum_v pi(v) log pi(v)`` averaged over the
response positions, slows that down. ``entropy_coef`` is ``0.0`` by default: no entropy is computed,
so the loss, the gradients and the logged metrics are exactly those of the stages without the bonus.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from alignment.rl.masked import masked_mean


def entropy_coef(cfg: dict) -> float:
    """Reads the optional ``"entropy_coef"`` of a PPO / GRPO config.

    Args:
        cfg: Stage config.

    Returns:
        The coefficient (``0.0`` when absent).

    Raises:
        ValueError: If it is negative.
    """
    coef = float(cfg.get("entropy_coef", 0.0))
    if coef < 0:
        raise ValueError(f"entropy_coef must be >= 0, got {coef}")
    return coef


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the next-token distribution at every predicting position, in float32.

    Aligned with ``token_logprobs``: position ``t`` is the distribution that produced token ``t+1``.

    Args:
        logits: ``(B, T, V)`` logits.

    Returns:
        ``(B, T-1)`` entropies in nats.
    """
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean ``token_entropy`` over the response positions.

    Args:
        logits: ``(B, T, V)`` logits.
        mask: ``(B, T-1)`` action mask.

    Returns:
        A 0-d tensor (with gradients when ``logits`` has them).
    """
    return masked_mean(token_entropy(logits), mask)
