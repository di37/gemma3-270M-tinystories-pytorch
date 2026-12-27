"""How long the notebook's ``model.generate(context, 200)`` takes, without and with the KV cache.

Random bf16 weights of a size preset (as the notebook builds the model; trained weights take the same
time), one warm-up per path, then 200, 400 and again 400 new tokens each way (used by the generation and KV cache
chapters). Without the cache, twice the tokens take more than twice as long, because every step re-runs
the model on the whole, longer sequence; with it, every step feeds one token.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/time_generate.py [--size full] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, size_parser, synchronize

import time

import tiktoken
import torch

from architecture import Gemma3Model, load_model_config


def main() -> None:
    """Times two generations per path and prints the milliseconds per token."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.set_defaults(size="full")
    args = parser.parse_args()
    device = pick_device(args.device)
    torch.manual_seed(123)
    model_config = load_model_config(config_file(args.size, "model_config"), dtype=torch.bfloat16)  # as the notebook
    model = Gemma3Model(model_config).to(device).eval()
    context = torch.tensor([tiktoken.get_encoding("gpt2").encode_ordinary("Once upon a time there was a pumpkin.")],
                           device=device)
    for use_cache in (False, True):
        model.generate(context, 5, use_cache=use_cache)              # warm-up
        for n in (200, 400, 400):
            synchronize(device)
            t0 = time.perf_counter()
            model.generate(context, n, use_cache=use_cache)
            synchronize(device)
            dt = time.perf_counter() - t0
            label = "KV cache" if use_cache else "no cache"
            print(f"{device} {label}: {n} new tokens in {dt:.1f} s ({dt / n * 1000:.1f} ms per token on average)")


if __name__ == "__main__":
    main()
