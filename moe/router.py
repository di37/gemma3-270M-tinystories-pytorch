"""``TopKRouter``: picks ``top_k`` experts per token and how much each one contributes.

::

    logits = W x                         (n_experts scores per token)
    indices = top_k(logits)              (the chosen experts)
    weights = softmax(logits[indices])   (mixing weights, sum to 1 over the chosen experts only)
    probs   = softmax(logits)            (full distribution, used by the load-balancing loss)

The softmax over the selected experts (Mixtral style) keeps the output scale independent of
``n_experts``; the router is computed in float32 because small logit differences decide the routing.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class RouterOutput:
    """The routing decision for a flat batch of ``N`` tokens.

    Attributes:
        logits: ``(N, n_experts)`` float32 router logits.
        probs: ``(N, n_experts)`` softmax over all experts.
        indices: ``(N, top_k)`` chosen experts, best first.
        weights: ``(N, top_k)`` mixing weights of the chosen experts (rows sum to 1).
    """

    logits: torch.Tensor
    probs: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor


class TopKRouter(nn.Module):
    """A bias-free linear gate followed by top-k selection.

    Attributes:
        proj: ``Linear(emb_dim, n_experts)``.
        top_k: Experts per token.
    """

    def __init__(self, emb_dim: int, n_experts: int, top_k: int, dtype: torch.dtype) -> None:
        """Builds the gate.

        Args:
            emb_dim: Width of the hidden states.
            n_experts: Number of experts to choose from.
            top_k: Experts per token.
            dtype: Weight dtype.
        """
        super().__init__()
        self.proj = nn.Linear(emb_dim, n_experts, bias=False, dtype=dtype)
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> RouterOutput:
        """Routes every token.

        Args:
            x: ``(N, emb_dim)`` flattened hidden states.

        Returns:
            The routing decision.
        """
        logits = self.proj(x).float()
        top_logits, indices = torch.topk(logits, self.top_k, dim=-1)
        return RouterOutput(logits=logits, probs=torch.softmax(logits, dim=-1), indices=indices,
                            weights=torch.softmax(top_logits, dim=-1))
