"""Does the sliding window block anything at the training block size? (architecture chapter)

Compares the global and local masks of a size preset (default ``full``: window 512) at 128, 512 and 640
positions and prints the size of the RoPE tables. Built on the ``meta`` device, so it is instant.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/window_vs_block.py [--size tiny|small|full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, meta_model, size_parser

import torch

from architecture import load_model_config

DEFAULT_SIZE = "full"                 # the shipped 270M shape, whatever $SIZE says



def main() -> None:
    """Prints, per length, whether the two masks are equal and how many extra pairs the local one blocks."""
    size = size_parser(__doc__.splitlines()[0], device=False, default=DEFAULT_SIZE).parse_args().size
    model = meta_model(load_model_config(config_file(size, "model_config")))
    print(f"preset {size}: sliding_window {model.cfg['sliding_window']}")
    for seq_len in (128, 512, 640):
        g, local = model._create_masks(seq_len, "cpu")
        print(f"seq_len {seq_len}: local mask == global mask? {torch.equal(g, local)}; "
              f"extra blocked pairs in local: {int((local & ~g).sum())}")
    print("RoPE table shape:", tuple(model.cos_local.shape), "x 4 tables")


if __name__ == "__main__":
    main()
