"""Rollouts shared by PPO and GRPO: pick prompts, sample responses, pack them, score them.

Layout of a packed batch (right-padded; P = prompt token, R = response token, . = padding)::

    input_ids       [P P P R R R .]
    attention_mask  [1 1 1 1 1 1 0]
    action_mask       [0 0 1 1 1 0]      one shorter: position t holds the log-prob of token t+1,
                                         so 1 marks the positions that *produced* response tokens.
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager
from typing import TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from alignment.data.instruct import EOS_ID, PAD_ID
from alignment.rl.sampling import generate, kv_cache_enabled

T = TypeVar("T")
SAMPLING_KEYS = ("max_new_tokens", "temperature", "top_k")


def sampling_settings(cfg: dict) -> dict:
    """The sampling part of a stage config.

    Args:
        cfg: PPO / GRPO config.

    Returns:
        ``{"max_new_tokens", "temperature", "top_k", "top_p", "use_kv_cache"}``. ``top_p`` and
        ``use_kv_cache`` are optional config keys (absent = ``None`` / ``False``: no nucleus filter,
        no cache).
    """
    return {**{k: cfg[k] for k in SAMPLING_KEYS}, "top_p": cfg.get("top_p"),
            "use_kv_cache": kv_cache_enabled(cfg)}


def select_prompts(prompts: list[T], step: int, batch_size: int) -> list[T]:
    """The step-th batch of prompts, cycling through the whole pool and wrapping around its end.

    Args:
        prompts: The prompt pool.
        step: 0-based step number.
        batch_size: Prompts per step.

    Returns:
        ``batch_size`` prompts.
    """
    start = (step * batch_size) % len(prompts)
    return [prompts[(start + i) % len(prompts)] for i in range(batch_size)]


def pack(prompts: list[list[int]], responses: list[list[int]], pad_id: int = PAD_ID) -> dict[str, torch.Tensor]:
    """Packs prompt + response rows into one right-padded batch.

    Args:
        prompts: Prompt token ids per row.
        responses: Response token ids per row.
        pad_id: Padding id.

    Returns:
        ``{"input_ids": (B, T), "attention_mask": (B, T), "action_mask": (B, T-1)}``.
    """
    rows = [p + r for p, r in zip(prompts, responses, strict=True)]
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
    action_mask = torch.zeros(len(rows), width - 1)
    for i, (p, r) in enumerate(zip(prompts, responses, strict=True)):
        input_ids[i, :len(p) + len(r)] = torch.tensor(p + r)
        attention_mask[i, :len(p) + len(r)] = 1
        action_mask[i, len(p) - 1:len(p) + len(r) - 1] = 1.0
    return {"input_ids": input_ids, "attention_mask": attention_mask, "action_mask": action_mask}


def token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """``log pi(token t+1 | tokens <= t)`` for every position, always in float32.

    Under bf16 autocast the logits are bf16; a log-softmax over 50,257 entries in bf16 loses about
    two decimal digits, enough to make PPO's probability ratios noisy. So upcast first.

    Args:
        logits: ``(B, T, V)``.
        input_ids: ``(B, T)``.

    Returns:
        ``(B, T-1)`` float32 log-probabilities.
    """
    logprobs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return logprobs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def sequence_logprobs(model: nn.Module, input_ids: torch.Tensor, ctx: AbstractContextManager) -> torch.Tensor:
    """``token_logprobs`` of ``model`` on ``input_ids`` without gradients.

    Args:
        model: A language model returning ``(logits, _)``.
        input_ids: ``(B, T)``.
        ctx: Autocast context.

    Returns:
        ``(B, T-1)`` float32 log-probabilities.
    """
    with ctx:
        logits, _ = model(input_ids)
    return token_logprobs(logits, input_ids)


@torch.no_grad()
def reward_scores(reward_model: nn.Module, batch: dict[str, torch.Tensor], ctx: AbstractContextManager) -> torch.Tensor:
    """Reward-model scores of a packed batch.

    Args:
        reward_model: A ``RewardModel``.
        batch: Packed batch with ``input_ids`` and ``attention_mask``.
        ctx: Autocast context.

    Returns:
        ``(B,)`` float32 scores.
    """
    with ctx:
        return reward_model(batch["input_ids"], batch["attention_mask"]).float()


def sample_batch(model: nn.Module, prompts: list[list[int]], sampling: dict, device: str,
                 ctx: AbstractContextManager) -> tuple[dict[str, torch.Tensor], list[list[int]], dict[str, float]]:
    """Samples one response per prompt and packs the result.

    Args:
        model: The policy language model.
        prompts: Prompt token ids.
        sampling: ``max_new_tokens``, ``temperature`` and (optional) ``top_k`` and ``use_kv_cache``.
        device: Where the packed batch goes.
        ctx: Autocast context.

    Returns:
        ``(batch on device, responses, generation stats)``; the stats are ``gen_seconds``,
        ``gen_tokens_per_s`` and ``response_len`` (mean tokens per response).
    """
    model.eval()
    start = time.perf_counter()
    responses = generate(model, prompts, sampling["max_new_tokens"], sampling["temperature"],
                         sampling.get("top_k"), ctx=ctx, use_cache=sampling.get("use_kv_cache", False),
                         top_p=sampling.get("top_p"))
    seconds = time.perf_counter() - start
    batch = {k: v.to(device) for k, v in pack(prompts, responses).items()}
    n_tokens = sum(len(r) for r in responses)
    stats = {"gen_seconds": seconds, "gen_tokens_per_s": n_tokens / max(seconds, 1e-9),
             "response_len": n_tokens / len(responses)}
    return batch, responses, stats


def eos_rate(responses: list[list[int]]) -> float:
    """Fraction of responses that ended with end-of-text (instead of hitting the length limit).

    Args:
        responses: Response token ids.

    Returns:
        A fraction in [0, 1].
    """
    return sum(r[-1:] == [EOS_ID] for r in responses) / len(responses)
