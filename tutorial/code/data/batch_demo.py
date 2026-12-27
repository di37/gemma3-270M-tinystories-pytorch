"""Draws batches with ``MemmapBatcher``: a tiny readable one, then a real 8 x 512 one (data chapter).

The tiny batch shows that the targets are the inputs shifted by one token. The real batch goes to the
device pre-training would use (CUDA, then the Apple GPU, then the CPU; ``--device`` overrides) and is
timed over 100 calls.

Run from the repository root::

    .venv/bin/python tutorial/code/data/batch_demo.py [--device auto|cuda|mps|cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, require, synchronize

import argparse
import time

import tiktoken
import torch

from core.runtime import DEVICE_CHOICES, Runtime
from training import MemmapBatcher


def show_tiny_batch(enc: tiktoken.Encoding) -> None:
    """Prints a seeded 2 x 8 validation batch and the first three prediction pairs.

    Args:
        enc: The GPT-2 tokenizer.
    """
    torch.manual_seed(0)
    x, y = MemmapBatcher(block_size=8, batch_size=2).get_batch("val")      # device "cpu" by default
    print("x:", x.tolist())
    print("y:", y.tolist())
    print("y[:, :-1] == x[:, 1:]:", torch.equal(y[:, :-1], x[:, 1:]))
    for t in range(3):
        print(f"  given {enc.decode(x[0, :t + 1].tolist())!r:40s} -> predict {enc.decode([y[0, t].item()])!r}")


def time_real_batch(device: str, calls: int = 100) -> None:
    """Draws 8 x 512 training batches on ``device`` and prints the time per call.

    Args:
        device: Where the batches go.
        calls: How many batches to time.
    """
    device_type = Runtime.resolve(device).device_type
    batcher = MemmapBatcher(block_size=512, batch_size=8, device=device, device_type=device_type)
    x, _ = batcher.get_batch("train")
    print("train batch:", tuple(x.shape), x.dtype, x.device)
    start = time.perf_counter()
    for _ in range(calls):
        batcher.get_batch("train")
    synchronize(device)
    print(f"get_batch 8 x 512 on {device}: {(time.perf_counter() - start) * 1000 / calls:.2f} ms per call")


def main() -> None:
    """Shows the tiny batch and times the real one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    device = pick_device(parser.parse_args().device)
    for split in ("train", "validation"):
        require(f"data/processed_datasets/{split}.bin")
    show_tiny_batch(tiktoken.get_encoding("gpt2"))
    time_real_batch(device)


if __name__ == "__main__":
    main()
