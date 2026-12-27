"""Tokens, stories and story lengths in the two token files (data chapter, Run it).

Every story ends with exactly one 50256, so the positions of 50256 mark the stories. Needs
``data/processed_datasets/{train,validation}.bin`` from ``01_data_preparation.py``.

Run from the repository root::

    .venv/bin/python tutorial/code/data/bin_stats.py [--data_dir data/processed_datasets]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require

import argparse

import numpy as np

EOT = 50256


def story_lengths(data: np.ndarray) -> np.ndarray:
    """Tokens per story, including its end-of-text.

    Args:
        data: The token ids of one split.

    Returns:
        One length per story.
    """
    ends = np.flatnonzero(data == EOT)
    return np.diff(np.concatenate(([-1], ends)))


def describe(split: str, data: np.ndarray) -> None:
    """Prints the counts and length statistics of one split.

    Args:
        split: ``"train"`` or ``"validation"``.
        data: Its token ids.
    """
    lengths = story_lengths(data)
    print(f"{split:10s} tokens {len(data):>12,d} | bytes {data.nbytes:>12,d} | stories {len(lengths):>10,d} "
          f"| last token is EOT: {data[-1] == EOT} | max id {data.max()}")
    print(f"{'':10s} story length: mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, "
          f"p90 {np.percentile(lengths, 90):.0f}, p99 {np.percentile(lengths, 99):.0f}, max {lengths.max()}")
    for limit in (128, 512):
        print(f"{'':10s} stories longer than {limit}: {100 * (lengths > limit).mean():.1f}%")


def main() -> None:
    """Prints the statistics of both splits."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_dir", default="data/processed_datasets")
    args = parser.parse_args()
    for split in ("train", "validation"):
        describe(split, np.memmap(require(f"{args.data_dir}/{split}.bin"), dtype=np.uint16, mode="r"))


if __name__ == "__main__":
    main()
