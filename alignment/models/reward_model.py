"""Reward model: a Gemma 3 backbone (initialised from the SFT model) plus a linear score head.

::

    prompt + story + EOS  ->  backbone  ->  h[last real token]  ->  Linear(emb_dim, 1)  ->  score

Why the last token: attention is causal, so it is the only position that has seen the whole prompt
and the whole response. Padding uses the same id as end-of-text (50256), so the last real token is
found from the attention mask, not by looking for the pad id. Trained with the Bradley-Terry loss
``-log sigmoid(score(chosen) - score(rejected))``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from alignment.models.heads import float32_head, scalar_head


def last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of each row's last real token.

    Args:
        attention_mask: ``(B, T)`` of 1s followed by 0s (right padding).

    Returns:
        ``(B,)`` indices.
    """
    return attention_mask.long().sum(dim=1) - 1


def pool_last(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """The hidden state at each row's last real token.

    Args:
        hidden: ``(B, T, D)`` hidden states.
        attention_mask: ``(B, T)`` right-padded mask.

    Returns:
        ``(B, D)``.
    """
    index = last_token_index(attention_mask).to(hidden.device)
    return hidden[torch.arange(hidden.size(0), device=hidden.device), index]


class RewardModel(nn.Module):
    """Scores a prompt + response sequence with one number.

    Attributes:
        backbone: A ``Gemma3Model``; only its ``hidden_states`` are used.
        head: ``Linear(emb_dim, 1)`` on the last real token.
    """

    def __init__(self, backbone: nn.Module) -> None:
        """Wraps a language model and adds a fresh score head.

        Args:
            backbone: A ``Gemma3Model`` (normally the SFT model).
        """
        super().__init__()
        self.backbone = backbone
        self.head = scalar_head(backbone.cfg["emb_dim"])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Scores each row.

        Args:
            input_ids: ``(B, T)`` right-padded token ids.
            attention_mask: ``(B, T)`` 1 for real tokens, 0 for padding.

        Returns:
            ``(B,)`` float32 scores.
        """
        hidden = self.backbone.hidden_states(input_ids)
        return float32_head(self.head, pool_last(hidden, attention_mask))


def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Mean of ``-log sigmoid(r_chosen - r_rejected)``: small when chosen outscores rejected.

    Args:
        r_chosen: ``(B,)`` scores of the chosen responses.
        r_rejected: ``(B,)`` scores of the rejected responses.

    Returns:
        The scalar loss (float32).
    """
    return -F.logsigmoid(r_chosen.float() - r_rejected.float()).mean()
