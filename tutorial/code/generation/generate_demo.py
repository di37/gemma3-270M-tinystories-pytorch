"""The two generators side by side on the chain's pre-trained model (generation chapter).

Samples with temperature 1.0 and top-k 50 three ways: ``Gemma3Model.generate`` on one prompt, the
alignment ``generate`` on a batch of two prompts of different lengths (each row stops at ``eos_id``), and
``Gemma3Model.generate`` again with ``eos_id`` (stops once every row has produced it). ``--eos_id 13``
pretends the full stop is the end token, to watch the stop rules work.

Run from the repository root::

    .venv/bin/python tutorial/code/generation/generate_demo.py [--size small] [--eos_id 50256] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import time

import tiktoken
import torch

from alignment.data.instruct import EOS_ID
from alignment.models.checkpoints import load_pretrained
from alignment.rl.sampling import generate

SAMPLING = {"temperature": 1.0, "top_k": 50}
NEW_TOKENS = 25


def batch_demo(model: torch.nn.Module, enc: tiktoken.Encoding, eos_id: int) -> None:
    """The alignment sampler on two prompts of different lengths.

    Args:
        model: The model, on its device.
        enc: The GPT-2 tokenizer.
        eos_id: The id that ends a row.
    """
    prompts = [enc.encode_ordinary("Once upon a time"), enc.encode_ordinary("A little girl went to the woods")]
    t0 = time.perf_counter()
    responses = generate(model, prompts, max_new_tokens=NEW_TOKENS, eos_id=eos_id, **SAMPLING)
    print(f"sampling.generate (eos_id={eos_id}) took {time.perf_counter() - t0:.2f} s")
    for p, r in zip(prompts, responses, strict=True):
        print(f"  prompt {len(p)} tokens -> {len(r)} new, ends with eos: {bool(r) and r[-1] == eos_id}")
        print("  ", repr(enc.decode(p + r)))


def main() -> None:
    """Runs the three samplings with seed 42."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--eos_id", type=int, default=EOS_ID)
    args = parser.parse_args()
    device = pick_device(args.device)
    model, _ = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    model = model.to(device).eval()
    enc = tiktoken.get_encoding("gpt2")
    torch.manual_seed(42)
    context = torch.tensor([enc.encode_ordinary("Once upon a time there was a pumpkin.")], device=device)
    y = model.generate(context, NEW_TOKENS, **SAMPLING)
    print("model.generate ->", y.shape[1] - context.shape[1], "new tokens:")
    print(repr(enc.decode(y[0].tolist())))
    batch_demo(model, enc, args.eos_id)
    y = model.generate(context, NEW_TOKENS, eos_id=args.eos_id, **SAMPLING)
    new = y[0, context.shape[1]:].tolist()
    print(f"model.generate(eos_id={args.eos_id}) -> {len(new)} new tokens, ends with eos: {new[-1] == args.eos_id}")
    print(repr(enc.decode(y[0].tolist())))


if __name__ == "__main__":
    main()
