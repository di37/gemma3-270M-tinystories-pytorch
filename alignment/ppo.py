import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# PPO for language models (the InstructGPT recipe), in small pieces:
#
#   1. reward per response token = -kl_coef * (log pi(token) - log pi_ref(token))
#      plus the reward-model score on the last response token          -> kl_shaped_rewards
#   2. advantages with GAE from those rewards and the value head        -> gae, masked_whiten
#   3. clipped surrogate loss for the policy, clipped value loss         -> ppo_policy_loss, ppo_value_loss
#   4. a few passes (ppo_epochs) over the same rollout batch              -> ppo_update
#
# The value head reads *detached* hidden states: value-loss gradients train only the head and never
# flow back into the language model, so fitting the critic cannot distort the policy.

import torch
import torch.nn as nn

from alignment.hidden import final_hidden, lm_logits
from alignment.reward_model import float32_head
from alignment.rollout import token_logprobs


class PolicyWithValue(nn.Module):
    """The language model plus a scalar value head on its final hidden states."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        emb_dim = lm.cfg["emb_dim"]
        self.value_head = nn.Linear(emb_dim, 1)
        nn.init.normal_(self.value_head.weight, std=1.0 / (emb_dim + 1) ** 0.5)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids):
        """(B, T) -> logits (B, T, V), values (B, T) in float32. One transformer pass for both."""
        hidden = final_hidden(self.lm, input_ids)
        values = float32_head(self.value_head, hidden.detach())   # detach: critic never trains the LM
        return lm_logits(self.lm, hidden), values


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def masked_whiten(x, mask, eps=1e-8):
    """Zero mean, unit variance over the masked entries; masked-out entries become 0."""
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + eps) * mask


def last_action_index(action_mask):
    positions = torch.arange(action_mask.size(1), device=action_mask.device).expand_as(action_mask)
    return torch.where(action_mask > 0, positions, -1).max(dim=1).values


def kl_shaped_rewards(scores, logprobs, ref_logprobs, action_mask, kl_coef):
    """(B, T-1) per-token rewards: a KL penalty on every response token, the score on the last one."""
    rewards = -kl_coef * (logprobs - ref_logprobs) * action_mask
    rows = torch.arange(rewards.size(0), device=rewards.device)
    bonus = torch.zeros_like(rewards)
    bonus[rows, last_action_index(action_mask)] = scores.to(rewards.dtype)
    return rewards + bonus


@torch.no_grad()
def gae(rewards, values, mask, gamma, lam):
    """Generalised Advantage Estimation, right to left over the masked (response) positions.

    delta_t = r_t + gamma * V_{t+1} - V_t ;  A_t = delta_t + gamma * lam * A_{t+1}
    After the last response token there is no next state, so V_{t+1} = 0 and A_{t+1} = 0.
    Returns (advantages, returns = advantages + values), both zero outside the mask.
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


def ppo_policy_loss(logprobs, old_logprobs, advantages, mask, clip_eps):
    """Clipped surrogate: mean over response tokens of max(-A * ratio, -A * clip(ratio))."""
    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    loss = masked_mean(torch.maximum(unclipped, clipped), mask)
    clipfrac = masked_mean(((ratio - 1.0).abs() > clip_eps).float(), mask)
    return loss, clipfrac


def ppo_value_loss(values, old_values, returns, mask, clip):
    """0.5 * max((V - R)^2, (V_clipped - R)^2), V_clipped kept within +-clip of the rollout's values."""
    clipped = old_values + torch.clamp(values - old_values, -clip, clip)
    return 0.5 * masked_mean(torch.maximum((values - returns) ** 2, (clipped - returns) ** 2), mask)


@torch.no_grad()
def prepare_advantages(rollout, cfg):
    """Adds rewards, advantages (whitened) and returns to a rollout dict; returns a new dict."""
    mask = rollout["action_mask"]
    rewards = kl_shaped_rewards(rollout["scores"], rollout["old_logprobs"], rollout["ref_logprobs"], mask,
                                cfg["kl_coef"])
    advantages, returns = gae(rewards, rollout["old_values"], mask, cfg["gamma"], cfg["lam"])
    return {**rollout, "rewards": rewards, "advantages": masked_whiten(advantages, mask), "returns": returns}


def clip_grad_norms(policy, max_norm):
    """Clip the language model's and the value head's gradients separately.

    One shared clip would let a large value-head gradient shrink the language model's step
    (detaching already keeps it from changing the step's direction). Returns both norms before clipping.
    """
    lm_norm = torch.nn.utils.clip_grad_norm_(policy.lm.parameters(), max_norm)
    value_norm = torch.nn.utils.clip_grad_norm_(policy.value_head.parameters(), max_norm)
    return float(lm_norm), float(value_norm)


def ppo_update(policy, optimizer, rollout, cfg, ctx):
    """ppo_epochs gradient steps on one rollout batch. Returns averaged statistics."""
    policy.train()
    mask = rollout["action_mask"]
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    for _ in range(cfg["ppo_epochs"]):
        with ctx:
            logits, values = policy(rollout["input_ids"])
        logprobs = token_logprobs(logits, rollout["input_ids"])
        pg_loss, clipfrac = ppo_policy_loss(logprobs, rollout["old_logprobs"], rollout["advantages"], mask,
                                            cfg["clip_eps"])
        v_loss = ppo_value_loss(values[:, :-1], rollout["old_values"], rollout["returns"], mask, cfg["value_clip"])
        loss = pg_loss + cfg["vf_coef"] * v_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norms(policy, cfg["grad_clip"])
        optimizer.step()
        stats = {"policy_loss": pg_loss, "value_loss": v_loss, "clipfrac": clipfrac,
                 "approx_kl": masked_mean(rollout["old_logprobs"] - logprobs.detach(), mask)}
        totals = {k: totals[k] + float(stats[k].detach()) / cfg["ppo_epochs"] for k in totals}
    return totals
