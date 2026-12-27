"""How many tokens top-k and top-p keep on the chain's pre-trained model, then a top-p story (generation chapter).

Feeds the first 64 tokens of a validation story and, at every position, counts how many tokens survive
top-p (nucleus) filtering at temperature 1.0 for a few values of ``p``, next to top-k's fixed 50. Then
samples one story with ``Gemma3Model.generate(..., top_p=0.9, eos_id=50256)`` (seed 42).

Run from the repository root::

    .venv/bin/python tutorial/code/generation/nucleus_demo.py [--size small] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import numpy as np
import tiktoken
import torch

from alignment.data.instruct import EOS_ID
from alignment.models.checkpoints import load_pretrained
from core.sampling import top_p_filter

POSITIONS = 64
TOP_PS = (0.5, 0.9, 0.95)
PROMPT = "Once upon a time, there was a little girl named Lily."


def nucleus_sizes(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Tokens kept by ``top_p_filter`` at every position.

    Args:
        logits: ``(T, vocab)`` float32 logits.
        top_p: The nucleus mass.

    Returns:
        ``(T,)`` counts.
    """
    return torch.isfinite(top_p_filter(logits, top_p)).sum(dim=-1)


def main() -> None:
    """Prints the nucleus sizes and one top-p sample."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    model, _ = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    model = model.to(device).eval()
    data = np.memmap(require("data/processed_datasets/validation.bin"), dtype=np.uint16, mode="r")
    ids = torch.from_numpy(data[:POSITIONS].astype(np.int64))[None, :].to(device)
    with torch.no_grad():
        logits = model(ids)[0][0].float()
    print(f"tokens kept over {POSITIONS} positions of a validation story (vocabulary {logits.size(-1):,}):")
    print("  top-k 50      : always 50")
    for p in TOP_PS:
        sizes = nucleus_sizes(logits, p).float()
        print(f"  top-p {p:<4}    : median {sizes.median().item():6.0f}, min {sizes.min().item():5.0f}, "
              f"max {sizes.max().item():6.0f}")
    enc = tiktoken.get_encoding("gpt2")
    torch.manual_seed(42)
    context = torch.tensor([enc.encode_ordinary(PROMPT)], device=device)
    out = model.generate(context, 120, temperature=1.0, top_p=0.9, eos_id=EOS_ID)[0, context.size(1):].tolist()
    ended = bool(out) and out[-1] == EOS_ID
    print(f"top-p 0.9 sample ({len(out)} new tokens, ended with <|endoftext|>: {ended}):")
    print(PROMPT + enc.decode(out[:-1] if ended else out))


if __name__ == "__main__":
    main()
