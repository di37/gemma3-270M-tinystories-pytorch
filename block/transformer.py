"""One Gemma 3 transformer block: attention and MLP, each wrapped in a pre-norm and a post-norm."""

import torch
import torch.nn as nn

from block.attention import GroupedQueryAttention
from block.feedforward import FeedForward
from block.kv_cache import CachedStep, KVCache
from block.rms_norm import RMSNorm


class TransformerBlock(nn.Module):
    """Attention + feed-forward with Gemma 3's four RMSNorms and two residual connections.

    ``x = x + post_attn_norm(attn(input_norm(x)))``, then ``x = x + post_ff_norm(ff(pre_ff_norm(x)))``.
    A block is either a sliding-window ("sliding_attention", local RoPE base) or a full-attention
    ("full_attention", global RoPE base) layer.

    Attributes:
        attn_type: ``"sliding_attention"`` or ``"full_attention"``.
        att: The ``GroupedQueryAttention`` layer.
        ff: The ``FeedForward`` layer.
        input_layernorm: Norm before attention.
        post_attention_layernorm: Norm after attention, before the residual add.
        pre_feedforward_layernorm: Norm before the MLP.
        post_feedforward_layernorm: Norm after the MLP, before the residual add.
    """

    def __init__(self, cfg: dict, attn_type: str) -> None:
        """Builds the block.

        Args:
            cfg: Model config (``emb_dim``, ``n_heads``, ``n_kv_groups``, ``head_dim``, ``qk_norm``,
                ``query_pre_attn_scalar``, ``hidden_dim``, ``dtype``).
            attn_type: ``"sliding_attention"`` or ``"full_attention"``.
        """
        super().__init__()
        self.attn_type = attn_type

        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            num_kv_groups=cfg["n_kv_groups"],
            head_dim=cfg["head_dim"],
            qk_norm=cfg["qk_norm"],
            query_pre_attn_scalar=cfg["query_pre_attn_scalar"],
            dtype=cfg["dtype"],
        )
        self.ff = FeedForward(cfg)
        self.input_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.pre_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        mask_global: torch.Tensor,
        mask_local: torch.Tensor,
        cos_global: torch.Tensor,
        sin_global: torch.Tensor,
        cos_local: torch.Tensor,
        sin_local: torch.Tensor,
    ) -> torch.Tensor:
        """Runs the block.

        Args:
            x: Hidden states of shape ``(B, T, emb_dim)``.
            mask_global: Causal mask ``(T, T)`` for full-attention layers (``True`` = blocked).
            mask_local: Causal sliding-window mask ``(T, T)`` for sliding layers.
            cos_global: RoPE cosine table for full-attention layers.
            sin_global: RoPE sine table for full-attention layers.
            cos_local: RoPE cosine table for sliding layers.
            sin_local: RoPE sine table for sliding layers.

        Returns:
            Hidden states of shape ``(B, T, emb_dim)``.
        """
        # Shortcut connection for attention block
        shortcut = x
        x = self.input_layernorm(x)

        if self.attn_type == "sliding_attention":
            attn_mask = mask_local
            cos = cos_local
            sin = sin_local
        else:
            attn_mask = mask_global
            cos = cos_global
            sin = sin_global

        x_attn = self.att(x, attn_mask, cos, sin)
        return self._finish(shortcut, x_attn)

    def _finish(self, shortcut: torch.Tensor, x_attn: torch.Tensor) -> torch.Tensor:
        """Post-attention norm and residual, then the MLP with its two norms and residual."""
        x_attn = self.post_attention_layernorm(x_attn)
        x = shortcut + x_attn

        # Shortcut connection for feed forward block
        shortcut = x
        x_ffn = self.pre_feedforward_layernorm(x)
        x_ffn = self.ff(x_ffn)
        x_ffn = self.post_feedforward_layernorm(x_ffn)
        x = shortcut + x_ffn
        return x

    def forward_cached(self, x: torch.Tensor, cache: KVCache, step: CachedStep) -> tuple[torch.Tensor, KVCache]:
        """Runs the block on new tokens, attending through this layer's KV cache.

        Args:
            x: Hidden states of the new tokens ``(B, T, emb_dim)``.
            cache: This layer's ``KVCache`` (a ``RollingKVCache`` for sliding layers).
            step: Slots, mask and RoPE rows for this block's attention type.

        Returns:
            ``(hidden states (B, T, emb_dim), the updated cache)``.
        """
        x_attn, cache = self.att.forward_cached(self.input_layernorm(x), cache, step)
        return self._finish(x, x_attn), cache
