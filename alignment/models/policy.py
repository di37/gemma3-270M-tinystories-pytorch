"""The PPO policy: the language model plus a value head on its final hidden states.

The value head reads *detached* hidden states: value-loss gradients train only the head and never
flow back into the language model, so fitting the critic cannot distort the policy.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from alignment.models.heads import float32_head, scalar_head


class PolicyWithValue(nn.Module):
    """The language model plus a scalar value head, computed in one transformer pass.

    Attributes:
        lm: The ``Gemma3Model`` being optimised.
        value_head: ``Linear(emb_dim, 1)`` estimating the value of each state.
    """

    def __init__(self, lm: nn.Module) -> None:
        """Wraps a language model and adds a fresh value head.

        Args:
            lm: A ``Gemma3Model`` (normally the SFT model).
        """
        super().__init__()
        self.lm = lm
        self.value_head = scalar_head(lm.cfg["emb_dim"])

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and values for every position.

        Args:
            input_ids: ``(B, T)`` token ids.

        Returns:
            ``(logits, values)``: ``(B, T, V)`` logits and ``(B, T)`` float32 values.
        """
        hidden = self.lm.hidden_states(input_ids)
        values = float32_head(self.value_head, hidden.detach())   # detach: critic never trains the LM
        return self.lm.logits(hidden), values
