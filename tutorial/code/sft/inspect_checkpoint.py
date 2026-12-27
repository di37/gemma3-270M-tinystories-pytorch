"""What the SFT checkpoint holds, and rebuilding the model from the file alone (SFT chapter, Run it).

Reads the chain's ``runs/tutorial/<size>/sft/sft_model.pt``: its keys, part of its ``model_config``, the
eval loss before and after SFT, then ``load_lm``, which rebuilds the right shape with no config file.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/inspect_checkpoint.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require, size_parser, stage_output

import torch

from alignment.models.checkpoints import load_lm


def main() -> None:
    """Prints the checkpoint's contents and the rebuilt model's parameter count."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    path = require(stage_output(args.size, "sft"))
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    print(sorted(ckpt))
    print({k: ckpt["model_config"][k] for k in ("n_layers", "emb_dim", "context_length", "dtype")})
    print(ckpt["eval_loss_before"], ckpt["eval_history"], ckpt["steps"])
    model, _, _ = load_lm(path)
    print(type(model).__name__, sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
