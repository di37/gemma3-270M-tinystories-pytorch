"""``Gemma3Model.generate`` with ``temperature=0`` on the chain's pre-trained model (generation chapter).

Prints the five greedy token ids, or the error if the device cannot run it, so you can check that
temperature 0 works on your machine's CPU and GPU.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/temp_zero.py [--size small] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import tiktoken
import torch

from alignment.models.checkpoints import load_pretrained


def main() -> None:
    """Generates five greedy tokens after "Once upon a time"."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    model, _ = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    model = model.to(device).eval()
    context = torch.tensor([tiktoken.get_encoding("gpt2").encode_ordinary("Once upon a time")], device=device)
    try:
        y = model.generate(context, 5, temperature=0)
        print(f"[{device}] no error; new token ids:", y[0, context.size(1):].tolist())
    except RuntimeError as err:
        print(f"[{device}] RuntimeError:", str(err).splitlines()[0])


if __name__ == "__main__":
    main()
