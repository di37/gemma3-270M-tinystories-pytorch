"""Statistics over the response positions of a packed batch (``action_mask`` = 1)."""

from __future__ import annotations

import torch


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` over the positions where ``mask`` is 1.

    Args:
        x: Values, any shape.
        mask: 0/1 tensor of the same shape.

    Returns:
        A 0-d tensor (0 when the mask is empty).
    """
    return (x * mask).sum() / mask.sum().clamp(min=1)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Zero mean, unit variance over the masked entries; masked-out entries become 0.

    Args:
        x: Values, e.g. ``(B, T-1)`` advantages.
        mask: 0/1 tensor of the same shape.
        eps: Added to the variance.

    Returns:
        Tensor of the same shape.
    """
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + eps) * mask
