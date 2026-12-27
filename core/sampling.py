"""Choosing the next token from a row of logits (shared by ``Gemma3Model.generate`` and alignment).

Three optional filters run in this order before the draw: temperature (rescales the logits), top-k
(keeps the ``k`` most likely tokens) and top-p / nucleus (keeps the smallest set of most likely tokens
whose probability mass reaches ``p``). With ``top_p=None`` (the default) the code path, and therefore
every sampled id, is exactly the temperature / top-k sampler used before top-p existed.
"""

from __future__ import annotations

import torch


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Masks every token outside the nucleus of each row with ``-inf``.

    Tokens are sorted by probability; a token is kept while the mass of the tokens ranked *above* it
    is still below ``top_p``. The token that makes the running sum cross ``top_p`` is therefore kept
    (the standard definition), and the most likely token is always kept.

    Args:
        logits: ``(B, V)`` logits (already divided by the temperature, possibly top-k filtered).
        top_p: Probability mass to keep, in ``(0, 1]``; ``1`` keeps every token.

    Returns:
        A new ``(B, V)`` tensor: the kept logits unchanged, the others ``-inf``.
    """
    if top_p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    drop_sorted = mass_before >= top_p
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def _check_top_p(top_p: float) -> None:
    """Raises ``ValueError`` unless ``0 < top_p <= 1``."""
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None) -> torch.Tensor:
    """Samples one token id per row, with temperature and optional top-k and top-p filtering.

    The computation runs in the dtype of ``logits``; callers that want float32 sampling from bf16
    logits upcast first (the alignment sampler does, ``Gemma3Model.generate`` keeps the original
    behaviour of sampling in the model's dtype).

    Args:
        logits: Next-token logits of shape ``(B, V)``.
        temperature: Divides the logits before the softmax; ``0`` means greedy (argmax).
        top_k: If set, only the ``top_k`` most likely tokens of each row can be drawn.
        top_p: If set, only the nucleus of each row (smallest set of most likely tokens whose
            probability reaches ``top_p``, after temperature and top-k) can be drawn.

    Returns:
        Token ids of shape ``(B,)``.

    Raises:
        ValueError: If ``top_p`` is not in ``(0, 1]``.
    """
    if top_p is not None:
        _check_top_p(top_p)
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
