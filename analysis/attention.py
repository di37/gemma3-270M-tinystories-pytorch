"""Per-head attention weights and Q/K/V of every layer, read without changing the model code.

``GroupedQueryAttention.forward`` computes its softmax weights internally and returns only the output,
so the weights are recomputed: a forward pre-hook records each attention module's input (the
normalised hidden states), and the module's own projections, QK-norms, RoPE tables and scaling turn it
into queries, keys, values and weights again. Everything used is public: ``model.blocks[i].att``
(``W_query``, ``W_key``, ``W_value``, ``q_norm``, ``k_norm``, ``scaling``, head counts),
``model.blocks[i].attn_type``, ``model.cfg["sliding_window"]`` and the RoPE buffers. The recomputation
is exact: ``weights @ values`` through ``out_proj`` reproduces each module's output (tested).

The capture runs one ordinary full-sequence forward pass from position 0, so it is unaffected by a KV
cache used elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

import torch
import torch.nn as nn

from block.rope import apply_rope

SLIDING = "sliding_attention"


@dataclass(frozen=True)
class LayerAttention:
    """What one attention layer computed for one input, on the CPU in float32.

    Attributes:
        layer: Index of the block.
        attn_type: ``"sliding_attention"`` (local) or ``"full_attention"`` (global).
        window: Sliding-window size for local layers, ``None`` for global ones.
        weights: Softmax attention weights ``(B, num_heads, T, T)``; row ``i`` sums to 1 over keys ``j <= i``.
        queries: Queries after QK-norm and RoPE, before scaling ``(B, num_heads, T, head_dim)``.
        keys: Keys after QK-norm and RoPE ``(B, num_kv_groups, T, head_dim)``.
        values: Values ``(B, num_kv_groups, T, head_dim)``.
    """

    layer: int
    attn_type: str
    window: int | None
    weights: torch.Tensor
    queries: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor

    @property
    def is_local(self) -> bool:
        """Whether this is a sliding-window layer."""
        return self.attn_type == SLIDING

    @property
    def name(self) -> str:
        """``"layer03_sliding_attention"``: used for file names and logging tags."""
        return f"layer{self.layer:02d}_{self.attn_type}"


class HistogramLogger(Protocol):
    """Anything with ``RunLogger.log_histogram``'s signature."""

    def log_histogram(self, name: str, values: Any, step: int) -> None:
        """Records the distribution of a tensor.

        Args:
            name: Tag.
            values: A tensor.
            step: The x-axis value.
        """


def causal_mask(seq_len: int, window: int | None = None, device: torch.device | None = None) -> torch.Tensor:
    """Boolean ``(T, T)`` mask, ``True`` where query ``i`` may *not* attend key ``j``.

    Args:
        seq_len: Sequence length ``T``.
        window: Sliding-window size: also block keys with ``i - j >= window``. ``None`` = causal only.
        device: Device of the mask.

    Returns:
        The mask (future keys always blocked).
    """
    i = torch.arange(seq_len, device=device)[:, None]
    j = torch.arange(seq_len, device=device)[None, :]
    blocked = j > i
    return blocked if window is None else blocked | (i - j >= window)


def _heads(projection: nn.Linear, x: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """``(B, T, d_in)`` -> projected and split into heads ``(B, n_heads, T, head_dim)``."""
    b, t, _ = x.shape
    return projection(x).view(b, t, n_heads, head_dim).transpose(1, 2)


def recompute_attention(model: nn.Module, layer: int, x: torch.Tensor) -> LayerAttention:
    """Recomputes one layer's queries, keys, values and attention weights from its input.

    Args:
        model: The ``Gemma3Model``.
        layer: Block index.
        x: The attention module's input ``(B, T, emb_dim)`` (after the block's input norm).

    Returns:
        The layer's attention, detached, on the CPU in float32.
    """
    block = model.blocks[layer]
    att, local = block.att, block.attn_type == SLIDING
    q = _heads(att.W_query, x, att.num_heads, att.head_dim)
    k = _heads(att.W_key, x, att.num_kv_groups, att.head_dim)
    v = _heads(att.W_value, x, att.num_kv_groups, att.head_dim)
    q = att.q_norm(q) if att.q_norm is not None else q
    k = att.k_norm(k) if att.k_norm is not None else k
    cos, sin = (model.cos_local, model.sin_local) if local else (model.cos_global, model.sin_global)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    scores = (q * att.scaling) @ k.repeat_interleave(att.group_size, dim=1).transpose(2, 3)
    window = model.cfg["sliding_window"] if local else None
    scores = scores.masked_fill(causal_mask(x.size(1), window, x.device), -torch.inf)
    weights = torch.softmax(scores, dim=-1)
    return LayerAttention(layer=layer, attn_type=block.attn_type, window=window,
                          **{name: t.detach().float().cpu() for name, t in
                             (("weights", weights), ("queries", q), ("keys", k), ("values", v))})


def _store_input(inputs: list, layer: int, module: nn.Module, args: tuple, kwargs: dict) -> None:
    """Forward pre-hook body: keeps the attention module's input ``x`` (first positional or keyword)."""
    inputs[layer] = (args[0] if args else kwargs["x"]).detach()


def _record_attention_inputs(model: nn.Module, input_ids: torch.Tensor) -> list[torch.Tensor]:
    """Runs one forward pass and returns every attention module's input, removing the hooks afterwards."""
    inputs: list[torch.Tensor | None] = [None] * len(model.blocks)
    handles = [block.att.register_forward_pre_hook(partial(_store_input, inputs, i), with_kwargs=True)
               for i, block in enumerate(model.blocks)]
    try:
        model.hidden_states(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return inputs


@torch.no_grad()
def capture_attention(model: nn.Module, input_ids: torch.Tensor) -> list[LayerAttention]:
    """Attention of every layer for one batch of token ids.

    Args:
        model: A ``Gemma3Model`` (put it in eval mode first).
        input_ids: Token ids ``(B, T)`` on the model's device, ``T <= context_length``.

    Returns:
        One ``LayerAttention`` per block, in order.

    Raises:
        ValueError: If ``T`` exceeds the model's context length.
    """
    if input_ids.size(1) > model.cfg["context_length"]:
        raise ValueError(f"{input_ids.size(1)} tokens exceed context_length {model.cfg['context_length']}")
    inputs = _record_attention_inputs(model, input_ids)
    return [recompute_attention(model, layer, x) for layer, x in enumerate(inputs)]


def mean_attention_distance(layer_map: LayerAttention) -> float:
    """How far back a layer looks: ``sum_j w_ij (i - j)``, averaged over queries, heads and batch.

    Args:
        layer_map: One layer's attention.

    Returns:
        The mean distance in tokens (below the window on sliding layers).
    """
    t = layer_map.weights.size(-1)
    distance = (torch.arange(t)[:, None] - torch.arange(t)[None, :]).clamp(min=0).float()
    return float((layer_map.weights * distance).sum(-1).mean())


def log_qkv_histograms(run: HistogramLogger, maps: list[LayerAttention], step: int = 0) -> None:
    """Sends every layer's query, key and value distributions to the logger.

    With ``RunLogger`` this writes TensorBoard (or W&B) histograms; the local JSONL backend ignores them.

    Args:
        run: An open ``RunLogger`` (or anything with ``log_histogram``).
        maps: Output of ``capture_attention``.
        step: The x-axis value, e.g. a training step.
    """
    for layer_map in maps:
        for short, values in (("q", layer_map.queries), ("k", layer_map.keys), ("v", layer_map.values)):
            run.log_histogram(f"{layer_map.name}/{short}", values, step=step)
