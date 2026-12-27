"""How often a random training window contains a story boundary, for a few window sizes (tokenizers chapter).

Draws 10,000 seeded random windows from ``train.bin`` per window size and counts the ones that contain
at least one end-of-text id (50256).

Run from the repository root::

    .venv/bin/python tutorial/code/data/window_boundaries.py [--blocks 128 512]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require

import argparse

import numpy as np

EOT = 50256
WINDOWS = 10_000


def share_with_boundary(data: np.ndarray, block: int, rng: np.random.Generator) -> float:
    """Share of random windows of ``block`` tokens that contain an end-of-text.

    Args:
        data: The token ids of ``train.bin``.
        block: Window length in tokens.
        rng: Random generator for the start positions.

    Returns:
        A fraction between 0 and 1.
    """
    starts = rng.integers(0, len(data) - block, WINDOWS)
    return float(np.mean([(data[s:s + block] == EOT).any() for s in starts]))


def main() -> None:
    """Prints the share for every window size."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--data_dir", default="data/processed_datasets")
    args = parser.parse_args()
    data = np.memmap(require(f"{args.data_dir}/train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)
    for block in args.blocks:
        print(f"block {block}: {share_with_boundary(data, block, rng):.1%} of random windows contain an end-of-text")


if __name__ == "__main__":
    main()
