"""PPO for language models (the InstructGPT recipe), in small pieces.

1. Reward per response token = ``-kl_coef * (log pi(token) - log pi_ref(token))``, plus the
   reward-model score on the last response token (``kl_shaped_rewards``).
2. Advantages with GAE from those rewards and the value head (``gae``, ``masked_whiten``).
3. Clipped surrogate loss for the policy, clipped value loss (``ppo_policy_loss``, ``ppo_value_loss``).
4. A few passes (``ppo_epochs``) over the same rollout batch (``ppo_update``), optionally with an
   entropy bonus ``- entropy_coef * H`` (``alignment/rl/entropy.py``; off by default).

The policy model itself (``PolicyWithValue``) lives in ``alignment/models/policy.py``.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import torch

from alignment.models.policy import PolicyWithValue
from alignment.rl.entropy import entropy_coef, masked_entropy
from alignment.rl.masked import masked_mean, masked_whiten
from alignment.rl.rollout import token_logprobs
from core.precision import clip_grad_norm_


def last_action_index(action_mask: torch.Tensor) -> torch.Tensor:
    """Index of each row's last response position.

    Args:
        action_mask: ``(B, T-1)`` 0/1 mask.

    Returns:
        ``(B,)`` indices (-1 for a row without actions).
    """
    positions = torch.arange(action_mask.size(1), device=action_mask.device).expand_as(action_mask)
    return torch.where(action_mask > 0, positions, -1).max(dim=1).values


def kl_shaped_rewards(scores: torch.Tensor, logprobs: torch.Tensor, ref_logprobs: torch.Tensor,
                      action_mask: torch.Tensor, kl_coef: float) -> torch.Tensor:
    """Per-token rewards: a KL penalty on every response token, the score on the last one.

    Args:
        scores: ``(B,)`` reward-model scores.
        logprobs: ``(B, T-1)`` policy log-probs at sampling time.
        ref_logprobs: ``(B, T-1)`` reference log-probs.
        action_mask: ``(B, T-1)`` response positions.
        kl_coef: Strength of the KL penalty.

    Returns:
        ``(B, T-1)`` rewards, zero outside the mask.
    """
    rewards = -kl_coef * (logprobs - ref_logprobs) * action_mask
    rows = torch.arange(rewards.size(0), device=rewards.device)
    bonus = torch.zeros_like(rewards)
    bonus[rows, last_action_index(action_mask)] = scores.to(rewards.dtype)
    return rewards + bonus


@torch.no_grad()
def gae(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float,
        lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised Advantage Estimation, right to left over the masked (response) positions.

    ``delta_t = r_t + gamma * V_{t+1} - V_t`` and ``A_t = delta_t + gamma * lam * A_{t+1}``. After the
    last response token there is no next state, so ``V_{t+1} = 0`` and ``A_{t+1} = 0``.

    Args:
        rewards: ``(B, T-1)`` per-token rewards.
        values: ``(B, T-1)`` values of the state before each action.
        mask: ``(B, T-1)`` response positions.
        gamma: Discount.
        lam: GAE lambda.

    Returns:
        ``(advantages, returns = advantages + values)``, both zero outside the mask.
    """
    advantages = torch.zeros_like(rewards)
    next_value = torch.zeros_like(rewards[:, 0])
    next_adv = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.size(1))):
        m = mask[:, t]
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        advantages[:, t] = (delta + gamma * lam * next_adv) * m
        next_value = values[:, t] * m
        next_adv = advantages[:, t]
    return advantages, (advantages + values) * mask


def ppo_policy_loss(logprobs: torch.Tensor, old_logprobs: torch.Tensor, advantages: torch.Tensor,
                    mask: torch.Tensor, clip_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped surrogate: mean over response tokens of ``max(-A * ratio, -A * clip(ratio))``.

    Args:
        logprobs: ``(B, T-1)`` current log-probs (with gradients).
        old_logprobs: ``(B, T-1)`` log-probs at sampling time.
        advantages: ``(B, T-1)`` whitened advantages.
        mask: ``(B, T-1)`` response positions.
        clip_eps: Clip range of the probability ratio.

    Returns:
        ``(loss, clipfrac)``: the scalar loss and the fraction of tokens whose ratio was clipped.
    """
    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss = masked_mean(torch.maximum(unclipped, clipped), mask)
    clipfrac = masked_mean(((ratio - 1.0).abs() > clip_eps).float(), mask)
    return loss, clipfrac


def ppo_value_loss(values: torch.Tensor, old_values: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor,
                   clip: float) -> torch.Tensor:
    """``0.5 * max((V - R)^2, (V_clipped - R)^2)``, ``V_clipped`` within +-clip of the rollout's values.

    Args:
        values: ``(B, T-1)`` current values.
        old_values: ``(B, T-1)`` values at sampling time.
        returns: ``(B, T-1)`` GAE returns.
        mask: ``(B, T-1)`` response positions.
        clip: Clip range of the value change.

    Returns:
        The scalar loss.
    """
    clipped = old_values + torch.clamp(values - old_values, -clip, clip)
    return 0.5 * masked_mean(torch.maximum((values - returns) ** 2, (clipped - returns) ** 2), mask)


@torch.no_grad()
def prepare_advantages(rollout: dict[str, torch.Tensor], cfg: dict) -> dict[str, torch.Tensor]:
    """Adds rewards, whitened advantages and returns to a rollout.

    Args:
        rollout: Packed batch with ``scores``, ``old_logprobs``, ``ref_logprobs``, ``old_values``.
        cfg: PPO config (``kl_coef``, ``gamma``, ``lam``).

    Returns:
        A new dict with ``rewards``, ``advantages`` and ``returns`` added.
    """
    mask = rollout["action_mask"]
    rewards = kl_shaped_rewards(rollout["scores"], rollout["old_logprobs"], rollout["ref_logprobs"], mask,
                                cfg["kl_coef"])
    advantages, returns = gae(rewards, rollout["old_values"], mask, cfg["gamma"], cfg["lam"])
    return {**rollout, "rewards": rewards, "advantages": masked_whiten(advantages, mask), "returns": returns}


def clip_grad_norms(policy: PolicyWithValue, max_norm: float,
                    optimizer: torch.optim.Optimizer | None = None) -> tuple[float, float]:
    """Clips the language model's and the value head's gradients separately.

    One shared clip would let a large value-head gradient shrink the language model's step
    (detaching already keeps it from changing the step's direction).

    Args:
        policy: The policy with its value head.
        max_norm: Maximum norm of each group.
        optimizer: The optimizer about to step; a ``MasterWeightOptimizer`` is clipped on its fp32
            master gradients (``None``: clip the parameters' own gradients).

    Returns:
        ``(lm_norm, value_norm)`` before clipping.
    """
    lm_norm = clip_grad_norm_(optimizer, policy.lm.parameters(), max_norm)
    value_norm = clip_grad_norm_(optimizer, policy.value_head.parameters(), max_norm)
    return float(lm_norm), float(value_norm)


def ppo_update(policy: PolicyWithValue, optimizer: torch.optim.Optimizer, rollout: dict[str, torch.Tensor],
               cfg: dict, ctx: AbstractContextManager) -> dict[str, float]:
    """``ppo_epochs`` gradient steps on one rollout batch.

    Args:
        policy: The policy with its value head.
        optimizer: Its optimizer.
        rollout: Output of ``prepare_advantages``.
        cfg: PPO config (``ppo_epochs``, ``clip_eps``, ``value_clip``, ``vf_coef``, ``grad_clip`` and the
            optional ``entropy_coef``, default 0).
        ctx: Autocast context of the forward passes.

    Returns:
        ``policy_loss``, ``value_loss``, ``clipfrac`` and ``approx_kl`` averaged over the epochs, plus
        ``entropy`` (mean over response tokens) when ``entropy_coef > 0``.
    """
    policy.train()
    mask = rollout["action_mask"]
    coef = entropy_coef(cfg)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    totals.update({"entropy": 0.0} if coef > 0 else {})
    for _ in range(cfg["ppo_epochs"]):
        with ctx:
            logits, values = policy(rollout["input_ids"])
        logprobs = token_logprobs(logits, rollout["input_ids"])
        pg_loss, clipfrac = ppo_policy_loss(logprobs, rollout["old_logprobs"], rollout["advantages"], mask,
                                            cfg["clip_eps"])
        v_loss = ppo_value_loss(values[:, :-1], rollout["old_values"], rollout["returns"], mask, cfg["value_clip"])
        loss = pg_loss + cfg["vf_coef"] * v_loss
        stats = {"policy_loss": pg_loss, "value_loss": v_loss, "clipfrac": clipfrac,
                 "approx_kl": masked_mean(rollout["old_logprobs"] - logprobs.detach(), mask)}
        if coef > 0:
            stats["entropy"] = masked_entropy(logits, mask)
            loss = loss - coef * stats["entropy"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norms(policy, cfg["grad_clip"], optimizer)
        optimizer.step()
        totals = {k: totals[k] + float(stats[k].detach()) / cfg["ppo_epochs"] for k in totals}
    return totals
