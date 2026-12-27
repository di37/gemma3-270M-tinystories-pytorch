"""LayerNorm and RMSNorm side by side on one small vector (foundations chapter).

LayerNorm subtracts the mean and divides by the standard deviation; RMSNorm only divides by the root
mean square. The script normalises ``[1, 2, 3, 10]`` both ways (by hand and with PyTorch's own layers),
then shows what each one ignores: both ignore a rescaling of the input, only LayerNorm ignores a shift.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/norms.py [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, size_parser

import torch
from handmade import layer_norm, rms_norm

VECTOR = (1.0, 2.0, 3.0, 10.0)


def fmt(t: torch.Tensor) -> str:
    """A vector rounded to 3 decimals.

    Args:
        t: A 1-D tensor.

    Returns:
        E.g. ``"[-0.8, -0.507, ...]"``.
    """
    return str([round(v, 3) for v in t.tolist()])


def main() -> None:
    """Prints both norms of the vector, the PyTorch checks and the shift / scale experiment."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    x = torch.tensor(VECTOR, device=device)
    d = x.numel()
    ones, zeros = torch.ones(d, device=device), torch.zeros(d, device=device)
    print(f"x = {fmt(x)}: mean {x.mean().item():.3f}, std {x.std(unbiased=False).item():.3f}, "
          f"rms {x.pow(2).mean().sqrt().item():.3f}")
    ln, rms = layer_norm(x, ones, zeros), rms_norm(x, ones)
    print(f"LayerNorm(x) = {fmt(ln)}   mean {ln.mean().item():.3f}, std {ln.std(unbiased=False).item():.3f}")
    print(f"RMSNorm(x)   = {fmt(rms)}   mean {rms.mean().item():.3f}, rms {rms.pow(2).mean().sqrt().item():.3f}")
    torch_ln = torch.nn.LayerNorm(d, eps=1e-5).to(device)
    torch_rms = torch.nn.RMSNorm(d, eps=1e-6).to(device)
    with torch.no_grad():
        print(f"vs torch.nn.LayerNorm: max diff {(torch_ln(x) - ln).abs().max().item():.1e}; "
              f"vs torch.nn.RMSNorm: max diff {(torch_rms(x) - rms).abs().max().item():.1e}")
    for name, y in (("x * 7", x * 7), ("x + 5", x + 5)):
        same_ln = torch.allclose(layer_norm(y, ones, zeros), ln, atol=1e-4)
        same_rms = torch.allclose(rms_norm(y, ones), rms, atol=1e-4)
        print(f"{name}: LayerNorm unchanged {same_ln}, RMSNorm unchanged {same_rms}")
    print(f"learned parameters for width {d}: LayerNorm {2 * d} (gain and bias), RMSNorm {d} (gain only)")


if __name__ == "__main__":
    main()
