"""Decodes the tokens around the first end-of-text in ``validation.bin`` (data chapter, Run it).

Run from the repository root::

    .venv/bin/python tutorial/code/data/story_boundary.py [--data_dir data/processed_datasets]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require

import argparse

import numpy as np
import tiktoken


def main() -> None:
    """Prints the position of the first 50256, the ids around it and their text."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_dir", default="data/processed_datasets")
    path = require(f"{parser.parse_args().data_dir}/validation.bin")
    enc = tiktoken.get_encoding("gpt2")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    first_end = int(np.flatnonzero(data == 50256)[0])
    window = data[first_end - 12: first_end + 10].tolist()
    print("position of first end-of-text:", first_end)
    print(window)
    print(repr(enc.decode(window)))


if __name__ == "__main__":
    main()
