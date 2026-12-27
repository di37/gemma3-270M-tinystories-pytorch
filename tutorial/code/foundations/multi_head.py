"""From one attention head to several, then to shared key/value heads (foundations chapter).

1. Multi-head attention by hand: project, split the width into heads, attend per head, concatenate,
   project back; every shape printed. Checked against ``torch.nn.MultiheadAttention`` with the same weights.
2. Grouped-query attention (GQA) and multi-query attention (MQA): several query heads read one shared
   key/value head. Checked against ordinary multi-head attention whose key/value weights are copies,
   and the parameters and cached numbers per token compared for 4, 2 and 1 key/value heads.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/multi_head.py [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, size_parser

import torch
from handmade import attention, causal_mask, merge_heads, multi_head_attention, split_heads

D_MODEL, T = 8, 4


def weights(shape: tuple[int, int], generator: torch.Generator, device: str) -> torch.Tensor:
    """A random weight matrix drawn on the CPU (same numbers on every device), scaled by 1/sqrt(fan-in).

    Args:
        shape: ``(d_in, d_out)``.
        generator: Seeded generator.
        device: Destination device.

    Returns:
        The matrix.
    """
    return (torch.randn(*shape, generator=generator) / shape[0] ** 0.5).to(device)


def multi_head_step_by_step(x: torch.Tensor, w: dict, n_heads: int) -> torch.Tensor:
    """Runs multi-head attention one step at a time and prints each shape.

    Args:
        x: Input ``(1, T, D_MODEL)``.
        w: ``{"q", "k", "v", "o"}`` weight matrices.
        n_heads: Number of heads.

    Returns:
        The output ``(1, T, D_MODEL)``.
    """
    q, k, v = x @ w["q"], x @ w["k"], x @ w["v"]
    print(f"x {tuple(x.shape)} -> Q, K, V {tuple(q.shape)}")
    q, k, v = (split_heads(t, n_heads) for t in (q, k, v))
    print(f"split into {n_heads} heads: {tuple(q.shape)}   (batch, head, position, d_head)")
    out, att = attention(q, k, v, causal_mask(T, device=x.device))
    print(f"per-head weights {tuple(att.shape)}; output per head {tuple(out.shape)}")
    for head in range(n_heads):
        print(f"  head {head}, last query's weights: {[round(a, 3) for a in att[0, head, -1].tolist()]}")
    merged = merge_heads(out)
    print(f"concatenate heads -> {tuple(merged.shape)}; project with W_o {tuple(w['o'].shape)} "
          f"-> {tuple((merged @ w['o']).shape)}")
    return merged @ w["o"]


def check_against_torch(x: torch.Tensor, w: dict, n_heads: int, ours: torch.Tensor) -> None:
    """Loads the same weights into ``nn.MultiheadAttention`` and compares the outputs.

    Args:
        x: Input ``(1, T, D_MODEL)``.
        w: The weight matrices (``x @ W`` convention; PyTorch stores the transpose).
        n_heads: Number of heads.
        ours: The hand-built output.
    """
    mha = torch.nn.MultiheadAttention(D_MODEL, n_heads, bias=False, batch_first=True).to(x.device)
    with torch.no_grad():
        mha.in_proj_weight.copy_(torch.cat([w["q"].T, w["k"].T, w["v"].T]))
        mha.out_proj.weight.copy_(w["o"].T)
        theirs, _ = mha(x, x, x, attn_mask=causal_mask(T, device=x.device), need_weights=False)
    print(f"torch.nn.MultiheadAttention vs by hand: max diff {(theirs - ours).abs().max().item():.1e}")


def check_gqa(x: torch.Tensor, generator: torch.Generator, n_heads: int = 4) -> None:
    """GQA equals MHA with copied key/value weights; prints parameters and cache size per head layout.

    Args:
        x: Input ``(1, T, D_MODEL)``.
        generator: Seeded generator.
        n_heads: Query heads.
    """
    d_head, device = D_MODEL // n_heads, str(x.device)
    print(f"\n{n_heads} query heads of {d_head}; key/value heads shared in groups:")
    mask = causal_mask(T, device=x.device)
    for n_kv in (4, 2, 1):
        w_q, w_o = weights((D_MODEL, n_heads * d_head), generator, device), weights((n_heads * d_head, D_MODEL),
                                                                                       generator, device)
        w_k, w_v = (weights((D_MODEL, n_kv * d_head), generator, device) for _ in range(2))
        shared, _ = multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, n_kv, mask)
        copies = [t.view(D_MODEL, n_kv, d_head).repeat_interleave(n_heads // n_kv, dim=1).reshape(D_MODEL, -1)
                  for t in (w_k, w_v)]
        plain, _ = multi_head_attention(x, w_q, *copies, w_o, n_heads, None, mask)
        params = sum(t.numel() for t in (w_q, w_k, w_v, w_o))
        name = {4: "MHA", 2: "GQA", 1: "MQA"}[n_kv]
        print(f"  {name} n_kv_heads={n_kv}: projection weights {params:3d}, K+V numbers cached per token "
              f"{2 * n_kv * d_head:2d}, equals MHA with copied K/V weights: "
              f"{torch.allclose(shared, plain, atol=1e-6)}")


def main() -> None:
    """Runs the step-by-step multi-head attention, the PyTorch check and the GQA comparison."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, T, D_MODEL, generator=generator).to(device)
    w = {name: weights((D_MODEL, D_MODEL), generator, device) for name in "qkvo"}
    ours = multi_head_step_by_step(x, w, n_heads=2)
    check_against_torch(x, w, 2, ours)
    check_gqa(x, generator)


if __name__ == "__main__":
    main()
