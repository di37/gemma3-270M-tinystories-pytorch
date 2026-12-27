"""Checks that ``Gemma3Model`` computes what the foundations chapter built by hand (architecture chapter).

Builds the size preset's ``Gemma3Model`` with random weights (seed 0; the RMSNorm gains, which start
at zero, are set to small random values so that the ``1 + w`` scaling is exercised), then feeds the
SAME weights to the hand-built functions of ``tutorial/code/foundations/handmade.py``:

1. RMSNorm: ``block.input_layernorm`` vs ``rms_norm`` with gain ``1 + w``.
2. Attention of a sliding layer and of a full layer: ``block.att`` vs ``multi_head_attention`` plus the
   three Gemma additions (QK-norm, RoPE written out here, the ``query_pre_attn_scalar`` scale) and the
   sliding-window mask (the input is ``sliding_window + 16`` positions long, so the window blocks keys).
   Also without the additions, and without the window, to show that they matter.
3. The GeGLU feed-forward: ``block.ff`` vs ``gated_feed_forward``.
4. A whole block with its four "sandwich" norms, assembled by hand.
5. Parameters of one Gemma block against the hand-built pre-norm block of ``one_block.py``.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/check_against_foundations.py [--size tiny|small|full] \\
        [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, size_parser

import torch
from foundations.handmade import causal_mask, gated_feed_forward, multi_head_attention, rms_norm

from architecture import Gemma3Model, load_model_config

BATCH, EXTRA = 2, 16                    # T = sliding_window + EXTRA, so the window always bites
EPS = 1e-6                                   # Gemma's RMSNorm epsilon


def build_model(size: str, device: str) -> Gemma3Model:
    """The preset's model with seeded random weights and non-trivial RMSNorm gains.

    Args:
        size: The size preset.
        device: Where the model lives.

    Returns:
        The model in eval mode, float32 weights.
    """
    torch.manual_seed(0)
    model = Gemma3Model(load_model_config(config_file(size, "model_config"), dtype=torch.float32)).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("scale"):                    # every RMSNorm gain, QK-norms included
                param.copy_(0.3 * torch.randn_like(param))
    return model.to(device)


def gain(norm: torch.nn.Module) -> torch.Tensor:
    """The effective gain of a Gemma RMSNorm (it stores ``w`` and multiplies by ``1 + w``).

    Args:
        norm: A ``block.rms_norm.RMSNorm``.

    Returns:
        ``1 + w``.
    """
    return 1.0 + norm.scale


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE written out: rotate channel pairs ``(i, i + d/2)`` by the angle of each position.

    Args:
        x: Queries or keys ``(B, heads, T, d)``.
        cos: Cosine table ``(context_length, d)`` of the model.
        sin: Sine table of the same shape.

    Returns:
        The rotated tensor.
    """
    half = x.size(-1) // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    t = x.size(2)
    return x * cos[:t] + rotated * sin[:t]


def hand_attention(model: Gemma3Model, layer: int, x: torch.Tensor, extras: bool = True,
                   window: bool = True) -> torch.Tensor:
    """One layer's attention from the hand-built functions with the layer's own weights.

    Args:
        model: The model whose weights are used.
        layer: Block index.
        x: The attention input ``(B, T, emb_dim)``.
        extras: Apply QK-norm, RoPE and Gemma's scale; ``False`` gives the plain Chapter 1 attention.
        window: Use the sliding window on a sliding layer; ``False`` uses the plain causal mask.

    Returns:
        The attention output ``(B, T, emb_dim)``.
    """
    block = model.blocks[layer]
    att, local = block.att, block.attn_type == "sliding_attention"
    cos, sin = (model.cos_local, model.sin_local) if local else (model.cos_global, model.sin_global)

    def _gemma_qk(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, k = rms_norm(q, gain(att.q_norm), EPS), rms_norm(k, gain(att.k_norm), EPS)
        return rope(q, cos, sin), rope(k, cos, sin)

    mask = causal_mask(x.size(1), model.cfg["sliding_window"] if local and window else None, x.device)
    out, _ = multi_head_attention(
        x, att.W_query.weight.T, att.W_key.weight.T, att.W_value.weight.T, att.out_proj.weight.T,
        att.num_heads, att.num_kv_groups, mask, scale=att.scaling if extras else None,
        qk_transform=_gemma_qk if extras else None)
    return out


def hand_block(model: Gemma3Model, layer: int, x: torch.Tensor) -> torch.Tensor:
    """A whole Gemma block from the hand-built pieces: pre-norm, sub-layer, post-norm, residual, twice.

    Args:
        model: The model whose weights are used.
        layer: Block index.
        x: The residual stream ``(B, T, emb_dim)``.

    Returns:
        The block output.
    """
    b = model.blocks[layer]
    attn = hand_attention(model, layer, rms_norm(x, gain(b.input_layernorm), EPS))
    x = x + rms_norm(attn, gain(b.post_attention_layernorm), EPS)
    ff_in = rms_norm(x, gain(b.pre_feedforward_layernorm), EPS)
    ff = gated_feed_forward(ff_in, b.ff.fc1.weight.T, b.ff.fc2.weight.T, b.ff.fc3.weight.T, approximate=True)
    return x + rms_norm(ff, gain(b.post_feedforward_layernorm), EPS)


def gemma_attention(model: Gemma3Model, layer: int, x: torch.Tensor) -> torch.Tensor:
    """The model's own attention module on ``x`` with the layer's mask and RoPE tables.

    Args:
        model: The model.
        layer: Block index.
        x: The attention input.

    Returns:
        ``model.blocks[layer].att(...)``.
    """
    block = model.blocks[layer]
    mask_global, mask_local = model._create_masks(x.size(1), x.device)
    if block.attn_type == "sliding_attention":
        return block.att(x, mask_local, model.cos_local, model.sin_local)
    return block.att(x, mask_global, model.cos_global, model.sin_global)


def gemma_block(model: Gemma3Model, layer: int, x: torch.Tensor) -> torch.Tensor:
    """The model's own block on ``x``.

    Args:
        model: The model.
        layer: Block index.
        x: The residual stream.

    Returns:
        ``model.blocks[layer](...)``.
    """
    mask_global, mask_local = model._create_masks(x.size(1), x.device)
    return model.blocks[layer](x, mask_global, mask_local, model.cos_global, model.sin_global,
                               model.cos_local, model.sin_local)


def report(name: str, ours: torch.Tensor, theirs: torch.Tensor) -> None:
    """Prints the largest difference and whether it is within float32 rounding.

    Args:
        name: What was compared.
        ours: The hand-built result.
        theirs: The model's result.
    """
    diff = (ours - theirs).abs().max().item()
    print(f"{name:52s} max diff {diff:.1e}  {'match' if diff < 1e-4 else 'DIFFERENT'}")


@torch.no_grad()
def main() -> None:
    """Runs every comparison for the preset's first sliding and first full layer."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    model = build_model(args.size, device)
    cfg = model.cfg
    print(f"preset {args.size}: {cfg['n_layers']} layers, emb_dim {cfg['emb_dim']}, {cfg['n_heads']} query heads, "
          f"{cfg['n_kv_groups']} key/value head(s), window {cfg['sliding_window']}")
    t = cfg["sliding_window"] + EXTRA
    print(f"input: {BATCH} sequences x {t} positions of random hidden states")
    x = torch.randn(BATCH, t, cfg["emb_dim"], generator=torch.Generator().manual_seed(1)).to(device)
    report("RMSNorm (input_layernorm of block 0)", rms_norm(x, gain(model.blocks[0].input_layernorm), EPS),
           model.blocks[0].input_layernorm(x))
    for kind in ("sliding_attention", "full_attention"):
        layer = cfg["layer_types"].index(kind)
        report(f"attention, layer {layer} ({kind})", hand_attention(model, layer, x), gemma_attention(model, layer, x))
        report("  same, without QK-norm, RoPE and Gemma's scale", hand_attention(model, layer, x, extras=False),
               gemma_attention(model, layer, x))
        if kind == "sliding_attention":
            report("  same, with a plain causal mask (no window)", hand_attention(model, layer, x, window=False),
                   gemma_attention(model, layer, x))
    ff = model.blocks[0].ff
    report("GeGLU feed-forward (block 0)", gated_feed_forward(x, ff.fc1.weight.T, ff.fc2.weight.T, ff.fc3.weight.T),
           ff(x))
    for layer in (0, cfg["n_layers"] - 1):
        report(f"whole block {layer} ({cfg['layer_types'][layer]})", hand_block(model, layer, x),
               gemma_block(model, layer, x))
    n_block = sum(p.numel() for p in model.blocks[0].parameters())
    norms = sum(p.numel() for n, p in model.blocks[0].named_parameters() if n.endswith("scale"))
    print(f"parameters of one Gemma block: {n_block:,} ({norms:,} of them RMSNorm gains)")


if __name__ == "__main__":
    main()
