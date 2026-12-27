"""RMSNorm and RoPE in isolation (architecture chapter, experiment 4).

A fresh ``RMSNorm(640)`` on a bfloat16 input of RMS about 25; then a fixed query and key placed at
different positions and rotated with RoPE (base 10,000, head_dim 256): the score depends only on their
distance. Last, how fast the slowest rotation pair turns at the two RoPE bases.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/norm_and_rope.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from block.rms_norm import RMSNorm
from block.rope import apply_rope, compute_rope_params

HEAD_DIM, CONTEXT = 256, 64


def rms(t: torch.Tensor) -> list[float]:
    """The root mean square of every vector in the first row, rounded.

    Args:
        t: A ``(1, n, dim)`` tensor.

    Returns:
        ``n`` values rounded to 4 decimals.
    """
    return [round(v, 4) for v in t.float().pow(2).mean(-1).sqrt()[0].tolist()]


def rotated(vec: torch.Tensor, pos: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Places ``vec`` at position ``pos``, applies RoPE and reads it back.

    Args:
        vec: A ``(HEAD_DIM,)`` vector.
        pos: Its position.
        cos: RoPE cosine table.
        sin: RoPE sine table.

    Returns:
        The rotated vector.
    """
    seq = torch.zeros(1, 1, CONTEXT, HEAD_DIM)
    seq[0, 0, pos] = vec
    return apply_rope(seq, cos, sin)[0, 0, pos]


def main() -> None:
    """Prints the RMSNorm check, three query-key scores and the slowest turn rates."""
    torch.manual_seed(0)
    x = 25 * torch.randn(1, 3, 640, dtype=torch.bfloat16)
    y = RMSNorm(640)(x)
    print("dtype in/out:", x.dtype, y.dtype, "| RMS before:", rms(x), "| after:", rms(y))
    cos, sin = compute_rope_params(head_dim=HEAD_DIM, theta_base=10_000, context_length=CONTEXT)
    q, k = torch.randn(HEAD_DIM), torch.randn(HEAD_DIM)
    for pq, pk in ((5, 3), (45, 43), (45, 3)):
        score = rotated(q, pq, cos, sin) @ rotated(k, pk, cos, sin)
        print(f"q at {pq:2d}, k at {pk:2d}: score {score.item():.4f}")
    for base in (10_000, 1_000_000):
        c, s = compute_rope_params(head_dim=HEAD_DIM, theta_base=base, context_length=2)
        print(f"base {base:>9,}: slowest pair turns {torch.atan2(s[1, 127], c[1, 127]).item():.2e} rad/position")


if __name__ == "__main__":
    main()
