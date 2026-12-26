import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# GRPO (Group Relative Policy Optimization, DeepSeekMath 2024): PPO without a value head.
#
# Sample k responses for the same prompt, score them, and use how much better each one is than its
# siblings as its advantage:   A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
# Every token of response i gets A_i. The KL to the reference model is a loss term (not a reward
# penalty), estimated per token with  exp(ref - logp) - (ref - logp) - 1  (always >= 0).

import torch

from alignment.ppo import masked_mean
from alignment.rollout import token_logprobs


def group_advantages(rewards, group_size, eps=1e-4):
    """(n_prompts * k,) rewards, grouped as consecutive blocks of k -> (n_prompts * k,) advantages."""
    groups = rewards.float().view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    return ((groups - mean) / (std + eps)).flatten()


def kl_k3(logprobs, ref_logprobs):
    """Per-token estimate of KL(pi || pi_ref) from samples of pi. Zero when the two agree."""
    log_ratio = ref_logprobs - logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(logprobs, old_logprobs, ref_logprobs, advantages, mask, clip_eps, kl_coef):
    """Clipped surrogate + kl_coef * KL, averaged over each response's tokens, then over responses."""
    ratio = torch.exp(logprobs - old_logprobs)
    adv = advantages.unsqueeze(1)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    kl = kl_k3(logprobs, ref_logprobs)
    per_token = -surrogate + kl_coef * kl
    per_response = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    stats = {"kl": float(masked_mean(kl.detach(), mask)),
             "clipfrac": float(masked_mean(((ratio.detach() - 1.0).abs() > clip_eps).float(), mask))}
    return per_response.mean(), stats


def grpo_update(model, optimizer, rollout, cfg, ctx):
    """grpo_epochs gradient steps on one batch of groups. Returns averaged statistics."""
    model.train()
    totals = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
    for _ in range(cfg["grpo_epochs"]):
        with ctx:
            logits, _ = model(rollout["input_ids"])
        logprobs = token_logprobs(logits, rollout["input_ids"])
        loss, stats = grpo_loss(logprobs, rollout["old_logprobs"], rollout["ref_logprobs"], rollout["advantages"],
                                rollout["action_mask"], cfg["clip_eps"], cfg["kl_coef"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        step = {"loss": float(loss.detach()), **stats}
        totals = {k: totals[k] + step[k] / cfg["grpo_epochs"] for k in totals}
    return totals
