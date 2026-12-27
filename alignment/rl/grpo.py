"""GRPO (Group Relative Policy Optimization, DeepSeekMath 2024): PPO without a value head.

Sample k responses for the same prompt, score them, and use how much better each one is than its
siblings as its advantage: ``A_i = (r_i - mean(r_group)) / (std(r_group) + eps)``. Every token of
response i gets ``A_i``. The KL to the reference model is a loss term (not a reward penalty),
estimated per token with ``exp(ref - logp) - (ref - logp) - 1`` (always >= 0). An optional entropy
bonus ``- entropy_coef * H`` per token (``alignment/rl/entropy.py``) is off by default.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import torch
import torch.nn as nn

from alignment.rl.entropy import entropy_coef, token_entropy
from alignment.rl.masked import masked_mean
from alignment.rl.rollout import token_logprobs
from core.precision import clip_grad_norm_


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    """Normalises rewards within each group of ``group_size`` consecutive responses.

    Args:
        rewards: ``(n_prompts * k,)`` scores, grouped as consecutive blocks of k.
        group_size: k, responses per prompt.
        eps: Added to the group standard deviation.

    Returns:
        ``(n_prompts * k,)`` advantages with zero mean per group.
    """
    groups = rewards.float().view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    return ((groups - mean) / (std + eps)).flatten()


def kl_k3(logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """Per-token estimate of KL(pi || pi_ref) from samples of pi; zero when the two agree.

    Args:
        logprobs: Policy log-probs of the sampled tokens.
        ref_logprobs: Reference log-probs of the same tokens.

    Returns:
        Non-negative estimates, same shape.
    """
    log_ratio = ref_logprobs - logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(logprobs: torch.Tensor, old_logprobs: torch.Tensor, ref_logprobs: torch.Tensor,
              advantages: torch.Tensor, mask: torch.Tensor, clip_eps: float, kl_coef: float,
              entropy: torch.Tensor | None = None,
              entropy_coef: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate + ``kl_coef * KL`` (- ``entropy_coef * H``), averaged per response, then over responses.

    Args:
        logprobs: ``(B, T-1)`` current log-probs (with gradients).
        old_logprobs: ``(B, T-1)`` log-probs at sampling time.
        ref_logprobs: ``(B, T-1)`` reference log-probs.
        advantages: ``(B,)`` one advantage per response.
        mask: ``(B, T-1)`` response positions.
        clip_eps: Clip range of the probability ratio.
        kl_coef: Weight of the KL term.
        entropy: Optional ``(B, T-1)`` per-token entropies (with gradients) for the entropy bonus.
        entropy_coef: Weight of the entropy bonus (used only with ``entropy``).

    Returns:
        ``(loss, {"kl", "clipfrac"})``, plus ``"entropy"`` (mean over response tokens) when given.
    """
    ratio = torch.exp(logprobs - old_logprobs)
    adv = advantages.unsqueeze(1)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    kl = kl_k3(logprobs, ref_logprobs)
    per_token = -surrogate + kl_coef * kl
    if entropy is not None:
        per_token = per_token - entropy_coef * entropy
    per_response = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    stats = {"kl": float(masked_mean(kl.detach(), mask)),
             "clipfrac": float(masked_mean(((ratio.detach() - 1.0).abs() > clip_eps).float(), mask))}
    if entropy is not None:
        stats["entropy"] = float(masked_mean(entropy.detach(), mask))
    return per_response.mean(), stats


def grpo_update(model: nn.Module, optimizer: torch.optim.Optimizer, rollout: dict[str, torch.Tensor], cfg: dict,
                ctx: AbstractContextManager) -> dict[str, float]:
    """``grpo_epochs`` gradient steps on one batch of groups.

    Args:
        model: The policy language model.
        optimizer: Its optimizer (a ``MasterWeightOptimizer`` clips and steps its fp32 master copy).
        rollout: Packed batch with ``old_logprobs``, ``ref_logprobs`` and ``advantages``.
        cfg: GRPO config (``grpo_epochs``, ``clip_eps``, ``kl_coef``, ``grad_clip`` and the optional
            ``entropy_coef``, default 0).
        ctx: Autocast context of the forward passes.

    Returns:
        ``loss``, ``kl`` and ``clipfrac`` averaged over the epochs, plus ``entropy`` when
        ``entropy_coef > 0``.
    """
    model.train()
    coef = entropy_coef(cfg)
    totals = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
    totals.update({"entropy": 0.0} if coef > 0 else {})
    for _ in range(cfg["grpo_epochs"]):
        with ctx:
            logits, _ = model(rollout["input_ids"])
        logprobs = token_logprobs(logits, rollout["input_ids"])
        entropy = token_entropy(logits) if coef > 0 else None
        loss, stats = grpo_loss(logprobs, rollout["old_logprobs"], rollout["ref_logprobs"], rollout["advantages"],
                                rollout["action_mask"], cfg["clip_eps"], cfg["kl_coef"], entropy, coef)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(optimizer, model.parameters(), cfg["grad_clip"])
        optimizer.step()
        step = {"loss": float(loss.detach()), **stats}
        totals = {k: totals[k] + step[k] / cfg["grpo_epochs"] for k in totals}
    return totals
