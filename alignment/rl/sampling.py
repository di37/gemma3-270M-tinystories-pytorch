"""Sampling with temperature and top-k that stops at end-of-text.

The baseline ``Gemma3Model`` has no KV cache and no padding mask, so every new token re-runs the whole
sequence. Prompts of different lengths are still batched: the batch is *right*-padded, and each row
reads the logits at its own last real position. Causal attention means a row's real tokens never
look at the padding to their right, so every row sees exactly what it would see alone::

    row 0: [p p p t t . . .]   <- reads logits at index 4, writes the new token at index 5
    row 1: [p p p p p p t .]   <- reads logits at index 6, writes the new token at index 7
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch
import torch.nn as nn

from alignment.data.instruct import EOS_ID, PAD_ID
from core.sampling import sample_next as _sample_next


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
    """Samples one token per row in float32 (bf16 logits are upcast first).

    Args:
        logits: ``(B, V)`` next-token logits.
        temperature: Softmax temperature; ``0`` means greedy.
        top_k: Restrict sampling to the ``top_k`` most likely tokens.

    Returns:
        ``(B,)`` token ids.
    """
    return _sample_next(logits.float(), temperature, top_k)


def _check_length(model: nn.Module, prompts: list[list[int]], max_new_tokens: int) -> None:
    """Raises ``ValueError`` if the longest prompt plus ``max_new_tokens`` exceeds the context."""
    longest = max(len(p) for p in prompts) + max_new_tokens
    if longest > model.cfg["context_length"]:
        raise ValueError(f"prompt + max_new_tokens = {longest} exceeds context_length {model.cfg['context_length']}")


@torch.no_grad()
def generate(model: nn.Module, prompts: list[list[int]], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, eos_id: int = EOS_ID,
             ctx: AbstractContextManager | None = None) -> list[list[int]]:
    """Samples a response for every prompt in one right-padded batch.

    Args:
        model: A model whose ``forward(ids)`` returns ``(logits, _)`` and with ``cfg["context_length"]``.
        prompts: Prompt token-id lists (any lengths).
        max_new_tokens: Upper bound on each response's length.
        temperature: Softmax temperature; ``0`` means greedy.
        top_k: Restrict sampling to the ``top_k`` most likely tokens.
        eos_id: A row stops after producing this id.
        ctx: Context to run forward passes in (autocast); ``None`` = no autocast.

    Returns:
        The new token ids of each row; a row that produced ``eos_id`` ends with it, a row that hit
        ``max_new_tokens`` does not.

    Raises:
        ValueError: If a prompt plus ``max_new_tokens`` does not fit in the context.
    """
    _check_length(model, prompts, max_new_tokens)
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
        next_ids = sample_next(logits[rows, lengths - 1], temperature, top_k)
        sampled = next_ids.tolist()                    # one device-to-host copy per step
        for i in torch.nonzero(~done).flatten().tolist():
            responses[i].append(sampled[i])
        seq[rows[~done], lengths[~done]] = next_ids[~done]
        lengths = lengths + (~done).long()
        done = done | (next_ids == eos_id)
        if bool(done.all()):
            break
    return responses
