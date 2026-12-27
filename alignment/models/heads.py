"""The scalar head shared by the reward model (score) and the PPO value head (value)."""

from __future__ import annotations

import torch
import torch.nn as nn


def scalar_head(emb_dim: int) -> nn.Linear:
    """A fresh ``Linear(emb_dim, 1)`` with a small normal init and a zero bias.

    The standard deviation ``1 / sqrt(emb_dim + 1)`` keeps the initial outputs around unit scale
    for unit-scale hidden states (the final RMSNorm output).

    Args:
        emb_dim: Width of the hidden states the head reads.

    Returns:
        The head, in float32.
    """
    head = nn.Linear(emb_dim, 1)
    nn.init.normal_(head.weight, std=1.0 / (emb_dim + 1) ** 0.5)
    nn.init.zeros_(head.bias)
    return head


def float32_head(head: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Runs a small scalar head in float32 even inside a bf16 autocast region.

    Args:
        head: A ``Linear(D, 1)``.
        x: Features of shape ``(..., D)``.

    Returns:
        float32 scores of shape ``(...)``.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        return head(x.float()).squeeze(-1)
