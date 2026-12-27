"""Transformer building blocks of the Gemma 3 model.

Modules:
    attention: ``GroupedQueryAttention`` (multi-query when ``num_kv_groups == 1``).
    feedforward: ``FeedForward``, the gated-GELU (GeGLU) MLP.
    rms_norm: ``RMSNorm`` with Gemma's zero-centred ``(1 + weight)`` scale.
    rope: ``compute_rope_params`` and ``apply_rope`` (rotary position embeddings).
    transformer: ``TransformerBlock``, attention and MLP with pre- and post-norms.
"""

from block.attention import GroupedQueryAttention
from block.feedforward import FeedForward
from block.rms_norm import RMSNorm
from block.rope import apply_rope, compute_rope_params
from block.transformer import TransformerBlock

__all__ = ["FeedForward", "GroupedQueryAttention", "RMSNorm", "TransformerBlock", "apply_rope", "compute_rope_params"]
