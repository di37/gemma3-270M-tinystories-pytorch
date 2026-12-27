"""The toy Gemma 3 config of the architecture chapter's experiments (shared by two scripts there).

A 100-token vocabulary, 32-wide embeddings, 4 heads of 8 channels and a sliding window of 4, so masks and
the reach of a changed token can be printed and read. ``masks_and_generate.py`` and ``reach.py`` import it.
"""

import torch


def toy_config(layer_types: list[str]) -> dict:
    """A tiny model config with the given layer types.

    Args:
        layer_types: One entry per layer, ``"sliding_attention"`` or ``"full_attention"``.

    Returns:
        A new config dict that ``Gemma3Model`` accepts (float32 weights).
    """
    return {
        "vocab_size": 100, "context_length": 64, "emb_dim": 32, "n_heads": 4,
        "n_layers": len(layer_types), "hidden_dim": 64, "head_dim": 8, "qk_norm": True,
        "n_kv_groups": 1, "rope_local_base": 10000.0, "rope_base": 1000000.0,
        "sliding_window": 4, "layer_types": list(layer_types),
        "dtype": torch.float32, "query_pre_attn_scalar": 8,
    }
