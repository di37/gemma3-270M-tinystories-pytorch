"""The gated-GELU feed-forward network (GeGLU) of each transformer block."""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """``fc3(gelu(fc1(x)) * fc2(x))``: a GELU gate times a linear "up" projection.

    Attributes:
        fc1: Gate projection ``emb_dim -> hidden_dim``.
        fc2: Up projection ``emb_dim -> hidden_dim``.
        fc3: Down projection ``hidden_dim -> emb_dim``.
    """

    def __init__(self, cfg: dict) -> None:
        """Builds the three bias-free projections.

        Args:
            cfg: Model config with ``emb_dim``, ``hidden_dim`` and ``dtype`` (a ``torch.dtype``).
        """
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the MLP.

        Args:
            x: Hidden states of shape ``(B, T, emb_dim)``.

        Returns:
            Tensor of shape ``(B, T, emb_dim)``.
        """
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.gelu(x_fc1, approximate="tanh") * x_fc2
        return self.fc3(x)
