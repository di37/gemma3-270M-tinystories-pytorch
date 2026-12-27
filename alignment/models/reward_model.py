"""Reward model: a Gemma 3 backbone (initialised from the SFT model) plus a linear score head.

::

    prompt + story + EOS  ->  backbone  ->  h[last real token]  ->  Linear(emb_dim, 1)  ->  score

Why the last token: attention is causal, so it is the only position that has seen the whole prompt
and the whole response. Padding uses the same id as end-of-text (50256), so the last real token is
found from the attention mask, not by looking for the pad id. Trained with the Bradley-Terry loss
``-log sigmoid(score(chosen) - score(rejected))`` (the default) or, with ``"loss": "margin"`` in the
reward config, the margin ranking loss ``max(0, margin - (score(chosen) - score(rejected)))``, which
stops pushing a pair apart once the chosen story leads by ``margin``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from alignment.models.heads import float32_head, scalar_head

PAIRWISE_LOSSES = ("bradley_terry", "margin")   # "loss" values of the reward config
DEFAULT_MARGIN = 1.0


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


def margin_ranking_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor,
                        margin: float = DEFAULT_MARGIN) -> torch.Tensor:
    """Mean of ``max(0, margin - (r_chosen - r_rejected))``: zero once chosen leads by ``margin``.

    Unlike Bradley-Terry, pairs that are already ranked with enough room contribute no gradient, so
    training concentrates on the pairs the model still gets wrong or nearly wrong.

    Args:
        r_chosen: ``(B,)`` scores of the chosen responses.
        r_rejected: ``(B,)`` scores of the rejected responses.
        margin: Required lead of the chosen score (``>= 0``).

    Returns:
        The scalar loss (float32).
    """
    chosen, rejected = r_chosen.float(), r_rejected.float()
    return F.margin_ranking_loss(chosen, rejected, torch.ones_like(chosen), margin=margin)


def check_loss_settings(loss: str, margin: float) -> None:
    """Validates the reward config's ``"loss"`` and ``"margin"``.

    Args:
        loss: ``"bradley_terry"`` or ``"margin"``.
        margin: Margin of the ranking loss.

    Raises:
        ValueError: If the loss name is unknown or the margin is negative.
    """
    if loss not in PAIRWISE_LOSSES:
        raise ValueError(f"unknown reward loss {loss!r}; expected one of {PAIRWISE_LOSSES}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")


def pairwise_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor, loss: str = "bradley_terry",
                  margin: float = DEFAULT_MARGIN) -> torch.Tensor:
    """The configured preference loss.

    Args:
        r_chosen: ``(B,)`` scores of the chosen responses.
        r_rejected: ``(B,)`` scores of the rejected responses.
        loss: ``"bradley_terry"`` (default) or ``"margin"``.
        margin: Margin of the ranking loss (ignored by Bradley-Terry).

    Returns:
        The scalar loss (float32).

    Raises:
        ValueError: If the settings are invalid.
    """
    check_loss_settings(loss, margin)
    if loss == "margin":
        return margin_ranking_loss(r_chosen, r_rejected, margin)
    return bradley_terry_loss(r_chosen, r_rejected)
