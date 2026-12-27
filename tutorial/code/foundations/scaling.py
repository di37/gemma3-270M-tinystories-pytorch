"""Why attention divides the scores by sqrt(d): dot products grow with the width (foundations chapter).

For query and key vectors whose entries are independent with mean 0 and variance 1, the dot product
``q . k`` has variance ``d``. Its spread therefore grows like ``sqrt(d)``, and an unscaled softmax over
16 keys becomes nearly one-hot as ``d`` grows, which leaves almost no gradient for the other keys.
Dividing by ``sqrt(d)`` brings the spread back to about 1 at every width.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/scaling.py [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, size_parser

import math

import torch
from handmade import softmax

WIDTHS = (4, 16, 64, 256, 1024)
N_QUERIES, N_KEYS = 2_000, 16


def score_stats(d: int, device: str) -> tuple[float, float, float]:
    """Spread of raw scores and the largest softmax weight, unscaled and scaled.

    Args:
        d: Width of the query and key vectors.
        device: Where to compute.

    Returns:
        ``(std of q.k, mean max weight unscaled, mean max weight with 1/sqrt(d))``.
    """
    generator = torch.Generator().manual_seed(d)
    q = torch.randn(N_QUERIES, 1, d, generator=generator).to(device)
    k = torch.randn(N_QUERIES, N_KEYS, d, generator=generator).to(device)
    scores = (q @ k.transpose(1, 2)).squeeze(1)                  # (N_QUERIES, N_KEYS)
    raw_max = softmax(scores).amax(dim=-1).mean().item()
    scaled_max = softmax(scores / math.sqrt(d)).amax(dim=-1).mean().item()
    return scores.std().item(), raw_max, scaled_max


def main() -> None:
    """Prints one line per width."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    print(f"{N_QUERIES} random queries, {N_KEYS} random keys each; uniform attention would give max weight "
          f"{1 / N_KEYS:.3f}")
    print("    d   std(q.k)   sqrt(d)   max weight, raw   max weight, / sqrt(d)")
    for d in WIDTHS:
        std, raw_max, scaled_max = score_stats(d, device)
        print(f"{d:5d}   {std:8.2f}   {math.sqrt(d):7.2f}   {raw_max:15.3f}   {scaled_max:21.3f}")


if __name__ == "__main__":
    main()
