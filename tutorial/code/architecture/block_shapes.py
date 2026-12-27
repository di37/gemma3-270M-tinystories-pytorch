"""Prints the weight shapes of one transformer block of a size preset (architecture chapter, Run it).

The default preset is ``full`` (the shape of ``config/model_config.json``).

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/block_shapes.py [--size tiny|small|full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import check_size, config_file

import argparse

import torch

from architecture import Gemma3Model, load_model_config

DEFAULT_SIZE = "full"                 # the shipped 270M shape, as before --size existed


def parse_size() -> str:
    """Reads ``--size`` from the command line.

    Returns:
        The size preset (default ``full``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=check_size, default=DEFAULT_SIZE, help="size preset (default: full)")
    return parser.parse_args().size


def main() -> None:
    """Builds the preset on the ``meta`` device and lists block 0's parameters."""
    with torch.device("meta"):
        model = Gemma3Model(load_model_config(config_file(parse_size(), "model_config"), dtype=torch.float32))
    for name, p in model.blocks[0].named_parameters():
        print(f"{name:36s} {tuple(p.shape)}")


if __name__ == "__main__":
    main()
