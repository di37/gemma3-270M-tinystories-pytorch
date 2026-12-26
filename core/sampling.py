"""Choosing the next token from a row of logits (shared by ``Gemma3Model.generate`` and alignment)."""

from __future__ import annotations

import torch


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
    """Samples one token id per row, with temperature and optional top-k filtering.

    The computation runs in the dtype of ``logits``; callers that want float32 sampling from bf16
    logits upcast first (the alignment sampler does, ``Gemma3Model.generate`` keeps the original
    behaviour of sampling in the model's dtype).

    Args:
        logits: Next-token logits of shape ``(B, V)``.
        temperature: Divides the logits before the softmax; ``0`` means greedy (argmax).
        top_k: If set, only the ``top_k`` most likely tokens of each row can be drawn.

    Returns:
        Token ids of shape ``(B,)``.
    """
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
