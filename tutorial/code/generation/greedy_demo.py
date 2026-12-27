"""Greedy decoding (temperature 0) through both generators, on the CPU and on the GPU (generation chapter).

Loads the chain's pre-trained model (``runs/tutorial/<size>/pretrain/best_model_params.pt``) with
``load_pretrained`` and decodes 12 tokens greedily three times per device: twice with
``Gemma3Model.generate`` and once with the alignment sampler. Greedy decoding gives the same tokens every
time, through both generators, on both devices.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/greedy_demo.py [--size small] [--devices cpu auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import tiktoken
import torch

from alignment.models.checkpoints import load_pretrained
from alignment.rl.sampling import generate

PROMPT = "Once upon a time"
NEW_TOKENS = 12


def greedy_report(model: torch.nn.Module, device: str, enc: tiktoken.Encoding) -> None:
    """Decodes greedily on ``device`` and prints whether the three decodes agree.

    Args:
        model: The pre-trained model.
        device: Where to run it.
        enc: The GPT-2 tokenizer.
    """
    model = model.to(device).eval()
    prompt = enc.encode_ordinary(PROMPT)
    context = torch.tensor([prompt], device=device)
    a = model.generate(context, NEW_TOKENS, temperature=0)[0, len(prompt):].tolist()
    b = model.generate(context, NEW_TOKENS, temperature=0)[0, len(prompt):].tolist()
    c = generate(model, [prompt], max_new_tokens=NEW_TOKENS, temperature=0)[0]
    print(f"[{device}] model.generate twice identical: {a == b}; same as alignment greedy: {a == c}")
    print(f"[{device}] {enc.decode(prompt + a)!r}")


def main() -> None:
    """Runs the greedy check on every requested device."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--devices", nargs="+", default=["cpu", "auto"], help="devices to compare")
    args = parser.parse_args()
    model, _ = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    enc = tiktoken.get_encoding("gpt2")
    for device in dict.fromkeys(pick_device(d) for d in args.devices):
        greedy_report(model, device, enc)


if __name__ == "__main__":
    main()
