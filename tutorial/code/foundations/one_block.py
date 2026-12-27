"""One transformer block assembled from the hand-built pieces, at the width of a size preset (foundations).

The block is the classic pre-norm layout::

    x = x + attention(rms_norm(x))        # tokens exchange information
    x = x + gated_mlp(rms_norm(x))        # each position is transformed on its own

The widths come from ``config/sizes/<size>/model_config.json`` (``emb_dim``, ``n_heads``, ``head_dim``,
``n_kv_groups``, ``hidden_dim``); only the JSON numbers are read, no project model code. The script
prints every shape, the parameter count, the size of each contribution to the residual stream, a
causality check, and how the gradient reaching the input changes with depth with and without the
residual connections.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/one_block.py [--size tiny|small|full] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, size_parser

import json

import torch
from handmade import causal_mask, gated_feed_forward, multi_head_attention, rms_norm

BATCH, T = 2, 8
DEPTHS = (1, 4, 16)


def block_params(cfg: dict, generator: torch.Generator, device: str) -> dict[str, torch.Tensor]:
    """Random weights for one block (drawn on the CPU, so every device gets the same numbers).

    Args:
        cfg: The preset's model config.
        generator: Seeded generator.
        device: Destination device.

    Returns:
        ``q, k, v, o`` attention matrices, ``gate, up, down`` MLP matrices and two norm gains.
    """
    d, h, kv, hd, ff = cfg["emb_dim"], cfg["n_heads"], cfg["n_kv_groups"], cfg["head_dim"], cfg["hidden_dim"]
    shapes = {"q": (d, h * hd), "k": (d, kv * hd), "v": (d, kv * hd), "o": (h * hd, d),
              "gate": (d, ff), "up": (d, ff), "down": (ff, d)}
    params = {name: (torch.randn(*s, generator=generator) / s[0] ** 0.5).to(device) for name, s in shapes.items()}
    return {**params, "norm1": torch.ones(d, device=device), "norm2": torch.ones(d, device=device)}


def block(x: torch.Tensor, p: dict[str, torch.Tensor], cfg: dict, residual: bool = True) -> dict[str, torch.Tensor]:
    """Runs one pre-norm block and keeps the intermediate tensors.

    Args:
        x: Residual stream ``(B, T, emb_dim)``.
        p: Weights from ``block_params``.
        cfg: The preset's model config.
        residual: Add the sub-layer outputs to the stream (``False`` replaces the stream instead).

    Returns:
        ``{"attn": attention output, "mid": stream after attention, "mlp": MLP output, "out": final stream}``.
    """
    mask = causal_mask(x.size(1), device=x.device)
    attn, _ = multi_head_attention(rms_norm(x, p["norm1"]), p["q"], p["k"], p["v"], p["o"],
                                   cfg["n_heads"], cfg["n_kv_groups"], mask)
    mid = x + attn if residual else attn
    mlp = gated_feed_forward(rms_norm(mid, p["norm2"]), p["gate"], p["up"], p["down"])
    return {"attn": attn, "mid": mid, "mlp": mlp, "out": mid + mlp if residual else mlp}


def rms(t: torch.Tensor) -> float:
    """Root mean square of a tensor.

    Args:
        t: Any tensor.

    Returns:
        ``sqrt(mean(t^2))``.
    """
    return t.pow(2).mean().sqrt().item()


def input_gradient(cfg: dict, depth: int, residual: bool, device: str) -> float:
    """RMS of the gradient that reaches the input through ``depth`` stacked blocks.

    Args:
        cfg: The preset's model config.
        depth: Number of blocks.
        residual: With or without residual connections.
        device: Where to compute.

    Returns:
        RMS of d(sum of outputs)/d(input).
    """
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(BATCH, T, cfg["emb_dim"], generator=generator).to(device).requires_grad_(True)
    stream = x
    for _ in range(depth):
        stream = block(stream, block_params(cfg, generator, device), cfg, residual)["out"]
    stream.sum().backward()
    return rms(x.grad)


def main() -> None:
    """Builds the block for the preset and prints shapes, parameters, contributions and the checks."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    cfg = json.loads(Path(config_file(args.size, "model_config")).read_text())
    print(f"preset {args.size}: emb_dim {cfg['emb_dim']}, {cfg['n_heads']} query heads x {cfg['head_dim']}, "
          f"{cfg['n_kv_groups']} key/value head(s), hidden {cfg['hidden_dim']}")
    generator = torch.Generator().manual_seed(0)
    p = block_params(cfg, generator, device)
    x = torch.randn(BATCH, T, cfg["emb_dim"], generator=generator).to(device)
    parts = block(x, p, cfg)
    for name in ("attn", "mid", "mlp", "out"):
        print(f"  {name:5s} {tuple(parts[name].shape)}")
    print(f"block parameters: {sum(t.numel() for t in p.values()):,}")
    print(f"residual stream rms: input {rms(x):.3f}, + attention {rms(parts['attn']):.3f}, "
          f"+ mlp {rms(parts['mlp']):.3f} -> output {rms(parts['out']):.3f}")
    edited = x.clone()
    edited[:, -1] += 1.0
    moved = (block(edited, p, cfg)["out"] - parts["out"]).abs().amax(dim=(0, 2))
    print("change the last position -> rows that move:", (moved > 1e-6).nonzero().flatten().tolist())
    for depth in DEPTHS:
        with_res, without = input_gradient(cfg, depth, True, device), input_gradient(cfg, depth, False, device)
        print(f"{depth:2d} blocks: gradient rms at the input, with residuals {with_res:.3e}, without {without:.3e}")


if __name__ == "__main__":
    main()
