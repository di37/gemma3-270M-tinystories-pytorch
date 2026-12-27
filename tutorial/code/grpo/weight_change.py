"""How far did RL move the weights? Compares a policy checkpoint with the SFT model it started from (GRPO chapter).

Loads both language models on the CPU and prints the largest absolute difference of any weight, the
relative size of the change of all weights together (``||after - before|| / ||before||``) and how many
weight tensors changed at all. A GRPO run whose advantages are all zero (``group_size`` 1) leaves every
weight exactly where it was.

Run from the repository root::

    .venv/bin/python tutorial/code/grpo/weight_change.py runs/tutorial/small/grpo/grpo_policy.pt [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require, size_parser, stage_output

import torch

from alignment.models.checkpoints import load_lm


def weight_change(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict[str, float]:
    """Summarises the difference between two state dicts with the same keys.

    Args:
        before: The starting weights.
        after: The trained weights.

    Returns:
        ``{"max_abs", "relative", "changed", "tensors"}``.
    """
    diffs = {k: (after[k].float() - before[k].float()) for k in before}
    norm_before = torch.sqrt(sum((v.float() ** 2).sum() for v in before.values()))
    norm_diff = torch.sqrt(sum((d ** 2).sum() for d in diffs.values()))
    return {"max_abs": max(float(d.abs().max()) for d in diffs.values()),
            "relative": float(norm_diff / norm_before),
            "changed": sum(bool(d.abs().max() > 0) for d in diffs.values()), "tensors": len(diffs)}


def main() -> None:
    """Prints the comparison of each checkpoint with the chain's SFT model."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("checkpoints", nargs="+", help="PPO / GRPO checkpoints to compare with the SFT model")
    args = parser.parse_args()
    sft = load_lm(require(stage_output(args.size, "sft")))[0].state_dict()
    for path in args.checkpoints:
        change = weight_change(sft, load_lm(require(path))[0].state_dict())
        print(f"{path}: largest change {change['max_abs']:.3g}, relative change {change['relative']:.3g}, "
              f"{change['changed']}/{change['tensors']} weight tensors changed")


if __name__ == "__main__":
    main()
