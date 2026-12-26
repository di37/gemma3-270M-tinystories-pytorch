import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Reward model: a Gemma 3 backbone (initialised from the SFT model) plus one linear layer that turns
# the hidden state of the sequence's last real token into a single score.
#
#   prompt + story + EOS  ->  backbone  ->  h[last real token]  ->  Linear(emb_dim, 1)  ->  score
#
# Why the last token: attention is causal, so it is the only position that has seen the whole
# prompt and the whole response. Padding uses the same id as end-of-text (50256), so the last real
# token is found from the attention mask, not by looking for the pad id.
# Trained with the Bradley-Terry loss: -log sigmoid(score(chosen) - score(rejected)).

import torch
import torch.nn as nn
import torch.nn.functional as F

from alignment.hidden import final_hidden


def last_token_index(attention_mask):
    """(B, T) mask of 1s then 0s (right padding) -> (B,) index of each row's last 1."""
    return attention_mask.long().sum(dim=1) - 1


def pool_last(hidden, attention_mask):
    """(B, T, D) -> (B, D): the hidden state at each row's last real token."""
    index = last_token_index(attention_mask).to(hidden.device)
    return hidden[torch.arange(hidden.size(0), device=hidden.device), index]


def float32_head(head, x):
    """Run a small scalar head in float32 even inside a bf16 autocast region."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return head(x.float()).squeeze(-1)


class RewardModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        emb_dim = backbone.cfg["emb_dim"]
        self.head = nn.Linear(emb_dim, 1)
        nn.init.normal_(self.head.weight, std=1.0 / (emb_dim + 1) ** 0.5)
        nn.init.zeros_(self.head.bias)

    def forward(self, input_ids, attention_mask):
        """(B, T) ids + mask -> (B,) float32 scores."""
        hidden = final_hidden(self.backbone, input_ids)
        return float32_head(self.head, pool_last(hidden, attention_mask))


def bradley_terry_loss(r_chosen, r_rejected):
    """Mean of -log sigmoid(r_chosen - r_rejected): small when chosen outscores rejected."""
    return -F.logsigmoid(r_chosen.float() - r_rejected.float()).mean()
