"""Prints the weight shapes of one transformer block of a size preset (architecture chapter, Run it).

The default preset is ``full`` (the shape of ``config/model_config.json``).

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/block_shapes.py [--size tiny|small|full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, meta_model, size_parser

from architecture import load_model_config

DEFAULT_SIZE = "full"                 # the shipped 270M shape, whatever $SIZE says



def main() -> None:
    """Builds the preset on the ``meta`` device and lists block 0's parameters."""
    size = size_parser(__doc__.splitlines()[0], device=False, default=DEFAULT_SIZE).parse_args().size
    model = meta_model(load_model_config(config_file(size, "model_config")))
    for name, p in model.blocks[0].named_parameters():
        print(f"{name:36s} {tuple(p.shape)}")


if __name__ == "__main__":
    main()
