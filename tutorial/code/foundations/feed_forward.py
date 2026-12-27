"""The feed-forward half of a block: GELU, the classic MLP and the gated GeGLU (foundations chapter).

1. ReLU, exact GELU and the tanh approximation of GELU at a few points, checked against PyTorch.
2. The classic MLP (widen 4x, GELU, narrow) and the gated MLP (two widening matrices, one through GELU
   as a gate), their shapes and parameter counts.
3. Both act on every position separately: the output at a position depends only on that position.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/feed_forward.py [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, size_parser

import torch
from handmade import feed_forward, gated_feed_forward, gelu

POINTS = (-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0)
D_MODEL, T = 8, 4


def _rand(generator: torch.Generator, device: str, *shape: int) -> torch.Tensor:
    """Random numbers drawn on the CPU (same everywhere), scaled by 1/sqrt(first dimension), moved to ``device``."""
    return (torch.randn(*shape, generator=generator) / shape[0] ** 0.5).to(device)


def activation_table(device: str) -> None:
    """Prints ReLU and both GELUs at ``POINTS`` and their largest difference from PyTorch's GELU.

    Args:
        device: Where to compute.
    """
    x = torch.tensor(POINTS, device=device)
    rows = {"relu": torch.relu(x), "gelu (erf)": gelu(x), "gelu (tanh)": gelu(x, approximate=True)}
    print("x            " + "".join(f"{p:8.2f}" for p in POINTS))
    for name, values in rows.items():
        print(f"{name:12s} " + "".join(f"{v:8.4f}" for v in values.tolist()))
    exact = (gelu(x) - torch.nn.functional.gelu(x)).abs().max().item()
    tanh = (gelu(x, True) - torch.nn.functional.gelu(x, approximate="tanh")).abs().max().item()
    print(f"vs torch.nn.functional.gelu: erf max diff {exact:.1e}, tanh max diff {tanh:.1e}")


def compare_mlps(device: str) -> None:
    """Builds both MLPs at ``D_MODEL`` = 8, prints shapes and parameters, and checks position-wise action.

    Args:
        device: Where to compute.
    """
    g = torch.Generator().manual_seed(0)
    x = _rand(g, device, 1, T, D_MODEL)
    w_up, w_down = _rand(g, device, D_MODEL, 4 * D_MODEL), _rand(g, device, 4 * D_MODEL, D_MODEL)
    hidden = 3 * D_MODEL                                     # Gemma's ratio: 2048 / 640 = 3.2; small preset 3
    w_gate, w_lin, w_out = (_rand(g, device, D_MODEL, hidden), _rand(g, device, D_MODEL, hidden),
                            _rand(g, device, hidden, D_MODEL))
    plain, gated = feed_forward(x, w_up, w_down), gated_feed_forward(x, w_gate, w_lin, w_out)
    print(f"\nclassic MLP: {tuple(x.shape)} -> widen to {tuple((x @ w_up).shape)} -> GELU -> {tuple(plain.shape)}, "
          f"parameters {w_up.numel() + w_down.numel()}")
    print(f"gated MLP:   {tuple(x.shape)} -> gate and up {tuple((x @ w_gate).shape)} each -> gelu(gate) * up -> "
          f"{tuple(gated.shape)}, parameters {w_gate.numel() + w_lin.numel() + w_out.numel()}")
    alone = gated_feed_forward(x[:, 2:3], w_gate, w_lin, w_out)
    print(f"position 2 run alone equals position 2 in the batch: {torch.allclose(alone[0, 0], gated[0, 2], atol=1e-6)}")


def main() -> None:
    """Prints the activation table and the MLP comparison."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    activation_table(device)
    compare_mlps(device)


if __name__ == "__main__":
    main()
