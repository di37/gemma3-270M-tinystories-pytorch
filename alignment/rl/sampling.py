"""Sampling with temperature and top-k that stops at end-of-text.

By default (``use_cache=False``) every new token re-runs the whole sequence. Prompts of different
lengths are still batched: the batch is *right*-padded, and each row reads the logits at its own last
real position. Causal attention means a row's real tokens never look at the padding to their right, so
every row sees exactly what it would see alone::

    row 0: [p p p t t . . .]   <- reads logits at index 4, writes the new token at index 5
    row 1: [p p p p p p t .]   <- reads logits at index 6, writes the new token at index 7

With ``use_cache=True`` (``"use_kv_cache": true`` in a stage config) the prompts are *left*-padded
instead, run once into a KV cache, and every step feeds one token per row. Each row's RoPE positions
start at its first real token and the padding is masked out, so a row again sees exactly what it would
see alone, and the newest token of every row sits in the same (last) column::

    row 0: [. . . p p p | t t]   offset 3: positions 0 1 2 | 3 4
    row 1: [p p p p p p | t t]   offset 0: positions 0 .. 5 | 6 7

Both paths draw the same random numbers in the same order, so a seeded run returns the same tokens.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

import torch
import torch.nn as nn

from alignment.data.instruct import EOS_ID, PAD_ID
from core.sampling import sample_next as _sample_next


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None) -> torch.Tensor:
    """Samples one token per row in float32 (bf16 logits are upcast first).

    Args:
        logits: ``(B, V)`` next-token logits.
        temperature: Softmax temperature; ``0`` means greedy.
        top_k: Restrict sampling to the ``top_k`` most likely tokens.
        top_p: Nucleus threshold, forwarded to ``core.sampling.sample_next`` as a keyword only when set
            (so the call works with a ``sample_next`` that has no ``top_p`` parameter).

    Returns:
        ``(B,)`` token ids.
    """
    if top_p is None:
        return _sample_next(logits.float(), temperature, top_k)
    return _sample_next(logits.float(), temperature, top_k, top_p=top_p)


def kv_cache_enabled(cfg: dict) -> bool:
    """Reads the optional ``"use_kv_cache"`` switch of a stage config (absent = ``False``).

    Args:
        cfg: PPO / GRPO / evaluation config.

    Returns:
        Whether sampling should use the KV cache.

    Raises:
        ValueError: If the key is present but not a boolean.
    """
    value = cfg.get("use_kv_cache", False)
    if not isinstance(value, bool):
        raise ValueError(f"use_kv_cache must be true or false, got {value!r}")
    return value


def _check_length(model: nn.Module, prompts: list[list[int]], max_new_tokens: int) -> None:
    """Raises ``ValueError`` if the longest prompt plus ``max_new_tokens`` exceeds the context."""
    longest = max(len(p) for p in prompts) + max_new_tokens
    if longest > model.cfg["context_length"]:
        raise ValueError(f"prompt + max_new_tokens = {longest} exceeds context_length {model.cfg['context_length']}")


def _record(responses: list[list[int]], next_ids: torch.Tensor, done: torch.Tensor) -> None:
    """Appends each still-running row's new token to its response (one device-to-host copy)."""
    sampled = next_ids.tolist()
    for i in torch.nonzero(~done).flatten().tolist():
        responses[i].append(sampled[i])


def _generate_uncached(model: nn.Module, prompts: list[list[int]], max_new_tokens: int, pick: Callable,
                       eos_id: int, ctx: AbstractContextManager | None) -> list[list[int]]:
    """Right-padded batch; every step re-runs the prefix (see the module docstring)."""
    device = next(model.parameters(), torch.empty(0)).device
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    width = int(lengths.max()) + max_new_tokens
    seq = torch.full((len(prompts), width), PAD_ID, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        seq[i, :len(p)] = torch.tensor(p, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    rows = torch.arange(len(prompts), device=device)
    responses = [[] for _ in prompts]
    for _ in range(max_new_tokens):
        cur = int(lengths.max())                       # nothing to the right of this is real yet
        with ctx or nullcontext():
            logits, _ = model(seq[:, :cur])
        next_ids = pick(logits[rows, lengths - 1])
        _record(responses, next_ids, done)
        seq[rows[~done], lengths[~done]] = next_ids[~done]
        lengths = lengths + (~done).long()
        done = done | (next_ids == eos_id)
        if bool(done.all()):
            break
    return responses


def _generate_cached(model: nn.Module, prompts: list[list[int]], max_new_tokens: int, pick: Callable,
                     eos_id: int, ctx: AbstractContextManager | None) -> list[list[int]]:
    """Left-padded batch run once into a KV cache, then one token per row per step."""
    device = next(model.parameters(), torch.empty(0)).device
    width = max(len(p) for p in prompts)
    offsets = torch.tensor([width - len(p) for p in prompts], device=device)
    seq = torch.full((len(prompts), width), PAD_ID, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        seq[i, width - len(p):] = torch.tensor(p, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    responses = [[] for _ in prompts]
    with ctx or nullcontext():
        logits, cache = model.forward_step(seq, model.new_cache(len(prompts), offsets=offsets), last_only=True)
    for step in range(max_new_tokens):
        next_ids = pick(logits[:, -1])
        _record(responses, next_ids, done)
        done = done | (next_ids == eos_id)
        if bool(done.all()) or step == max_new_tokens - 1:
            break
        with ctx or nullcontext():                     # finished rows keep feeding; their output is ignored
            logits, cache = model.forward_step(next_ids[:, None], cache, last_only=True)
    return responses


@torch.no_grad()
def generate(model: nn.Module, prompts: list[list[int]], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, eos_id: int = EOS_ID,
             ctx: AbstractContextManager | None = None, use_cache: bool = False,
             top_p: float | None = None) -> list[list[int]]:
    """Samples a response for every prompt in one batch.

    Args:
        model: A model whose ``forward(ids)`` returns ``(logits, _)`` and with ``cfg["context_length"]``;
            with ``use_cache`` also ``new_cache`` and ``forward_step`` (``Gemma3Model``).
        prompts: Prompt token-id lists (any lengths).
        max_new_tokens: Upper bound on each response's length.
        temperature: Softmax temperature; ``0`` means greedy.
        top_k: Restrict sampling to the ``top_k`` most likely tokens.
        eos_id: A row stops after producing this id.
        ctx: Context to run forward passes in (autocast); ``None`` = no autocast.
        use_cache: Decode with a KV cache (same tokens, much less compute per token).
        top_p: Nucleus threshold, passed to ``sample_next`` only when set.

    Returns:
        The new token ids of each row; a row that produced ``eos_id`` ends with it, a row that hit
        ``max_new_tokens`` does not.

    Raises:
        ValueError: If a prompt plus ``max_new_tokens`` does not fit in the context.
    """
    _check_length(model, prompts, max_new_tokens)
    run = _generate_cached if use_cache else _generate_uncached

    def _pick(logits: torch.Tensor) -> torch.Tensor:
        return sample_next(logits, temperature, top_k, top_p=top_p)

    return run(model, prompts, max_new_tokens, _pick, eos_id, ctx)
