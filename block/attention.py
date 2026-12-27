"""Grouped-query attention with optional QK-norm and RoPE, as used by Gemma 3."""

import torch
import torch.nn as nn

from block.kv_cache import CachedStep, KVCache, apply_rope_rows
from block.rms_norm import RMSNorm
from block.rope import apply_rope


class GroupedQueryAttention(nn.Module):
    """Causal self-attention where groups of query heads share one key/value head.

    With ``num_kv_groups == 1`` (Gemma 3 270M) every query head shares the same keys and values,
    i.e. multi-query attention.

    Attributes:
        num_heads: Number of query heads.
        num_kv_groups: Number of key/value heads.
        group_size: Query heads per key/value head.
        head_dim: Size of each head.
        d_out: ``num_heads * head_dim``.
        W_query: Query projection ``d_in -> d_out``.
        W_key: Key projection ``d_in -> num_kv_groups * head_dim``.
        W_value: Value projection ``d_in -> num_kv_groups * head_dim``.
        out_proj: Output projection ``d_out -> d_in``.
        q_norm: ``RMSNorm`` over each query head, or ``None``.
        k_norm: ``RMSNorm`` over each key head, or ``None``.
        scaling: Factor the queries are multiplied by before the dot product.
    """

    def __init__(
        self, d_in: int, num_heads: int, num_kv_groups: int, head_dim: int | None = None, qk_norm: bool = False,
        query_pre_attn_scalar: float | None = None, dtype: torch.dtype | None = None,
    ) -> None:
        """Builds the projections.

        Args:
            d_in: Model width (``emb_dim``).
            num_heads: Number of query heads.
            num_kv_groups: Number of key/value heads; must divide ``num_heads``.
            head_dim: Size of each head; defaults to ``d_in // num_heads``.
            qk_norm: Normalise queries and keys per head with RMSNorm (Gemma 3 does).
            query_pre_attn_scalar: Queries are scaled by ``query_pre_attn_scalar ** -0.5``
                (``head_dim ** -0.5`` when ``None``).
            dtype: Weight dtype of the projections.

        Raises:
            AssertionError: If the head counts or sizes do not divide evenly.
        """
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)

        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

        if query_pre_attn_scalar is not None:
            self.scaling = (query_pre_attn_scalar) ** -0.5
        else:
            self.scaling = (head_dim) ** -0.5

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Queries ``(B, num_heads, T, head_dim)``, keys and values ``(B, num_kv_groups, T, head_dim)``, QK-normed."""
        b, num_tokens, _ = x.shape

        # Apply projections
        queries = self.W_query(x)  # (b, num_tokens, num_heads * head_dim)
        keys = self.W_key(x)       # (b, num_tokens, num_kv_groups * head_dim)
        values = self.W_value(x)   # (b, num_tokens, num_kv_groups * head_dim)

        # Reshape
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        # Optional normalization
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)
        return queries, keys, values

    def _attend(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """Masked softmax attention of rotated queries over rotated keys, then the output projection."""
        b, _, num_tokens, _ = queries.shape

        # Expand K and V to match number of heads
        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        # Scale queries
        queries = queries * self.scaling

        # Attention
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1)

        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Attends every position to the unmasked positions.

        Args:
            x: Hidden states of shape ``(B, T, d_in)``.
            mask: Boolean ``(T, T)``; ``True`` marks the pairs that may *not* attend.
            cos: RoPE cosine table ``(context_length, head_dim)``.
            sin: RoPE sine table ``(context_length, head_dim)``.

        Returns:
            Tensor of shape ``(B, T, d_in)``.
        """
        queries, keys, values = self._project(x)

        # Apply RoPE
        queries = apply_rope(queries, cos, sin)
        keys = apply_rope(keys, cos, sin)
        return self._attend(queries, keys, values, mask)

    def forward_cached(self, x: torch.Tensor, cache: KVCache, step: CachedStep) -> tuple[torch.Tensor, KVCache]:
        """Attends the new tokens to the cached ones plus themselves, and caches their keys and values.

        Args:
            x: Hidden states of the new tokens ``(B, T, d_in)``.
            cache: This layer's cache (``n_kv_groups`` heads, keys already rotated).
            step: Slots, mask and RoPE rows of the new tokens for this layer's attention type.

        Returns:
            ``(output (B, T, d_in), the cache with the new tokens appended)``.
        """
        queries, keys, values = self._project(x)
        queries = apply_rope_rows(queries, step.cos, step.sin)
        keys = apply_rope_rows(keys, step.cos, step.sin)
        cache, keys, values = cache.append(keys, values, step.slots)
        return self._attend(queries, keys, values, step.mask), cache
