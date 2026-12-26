"""Root-mean-square layer normalisation, as in Gemma 3."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm with Gemma 3's zero-centred weights.

    Gemma 3 stores the scale as ``w`` around zero and multiplies by ``(1 + w)``, so a freshly
    initialised layer (``w = 0``) is the identity scale.

    Attributes:
        eps: Added to the mean square before the square root.
        scale: Zero-centred scale of shape ``(emb_dim,)``.
        shift: Optional bias of shape ``(emb_dim,)``, ``None`` unless ``bias=True``.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-6, bias: bool = False) -> None:
        """Initialises the layer.

        Args:
            emb_dim: Size of the last dimension to normalise.
            eps: Numerical floor inside the square root.
            bias: Whether to add a learned shift after scaling.
        """
        super().__init__()
        self.eps = eps
        # Gemma3 stores zero-centered weights and uses (1 + weight) during forward
        self.scale = nn.Parameter(torch.zeros(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalises over the last dimension.

        Args:
            x: Input of shape ``(..., emb_dim)``, any float dtype.

        Returns:
            Tensor of the same shape and dtype as ``x``.
        """
        # Match HF Gemma3: compute norm in float32, then scale by (1 + w)
        input_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f * torch.rsqrt(var + self.eps)
        out = x_norm * (1.0 + self.scale.float())

        if self.shift is not None:
            out = out + self.shift.float()

        return out.to(input_dtype)
