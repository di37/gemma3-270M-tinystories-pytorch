"""One forward pass of the full model with random weights, as pre-training runs it (architecture chapter).

float32 weights, bf16 autocast on a GPU, two random sequences of 512 tokens; prints the shapes and the
loss at initialisation next to ln(50257), the loss of a uniform guess. The device is picked like
pre-training picks it (CUDA, then the Apple GPU, then the CPU); ``--device cpu`` forces the CPU, where
autocast is off and the logits stay float32.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/forward_pass.py [--device auto|cuda|mps|cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device

import argparse
import math

import torch

from architecture import Gemma3Model, load_model_config
from core.runtime import DEVICE_CHOICES, Runtime

SEQ_LEN, BATCH, VOCAB = 512, 2, 50257


def main() -> None:
    """Runs the forward pass and prints dtypes, shapes and the initial loss."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    device = pick_device(parser.parse_args().device)
    runtime = Runtime.resolve(device)
    torch.manual_seed(123)
    model = Gemma3Model(load_model_config(dtype=torch.float32)).to(device).eval()
    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN), device=device)
    y = torch.randint(0, VOCAB, (BATCH, SEQ_LEN), device=device)
    with torch.no_grad(), runtime.autocast():
        hidden = model.hidden_states(x)
        logits, loss = model(x, y)
    print(f"device {device} | weights dtype: {model.out_head.weight.dtype} | hidden: {tuple(hidden.shape)} "
          f"| logits: {tuple(logits.shape)} {logits.dtype}")
    print(f"loss at init: {loss.item():.2f}   (uniform guess would be ln({VOCAB}) = {math.log(VOCAB):.2f})")


if __name__ == "__main__":
    main()
