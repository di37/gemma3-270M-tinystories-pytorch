"""Checks causality and the sliding window by behaviour: which outputs move when one input changes.

Architecture chapter, experiment 2. For one sliding layer, two stacked sliding layers and one global layer
(window 4, toy model on the CPU), token 0 is changed and the output positions whose logits move are listed;
then token 10 of a sliding + global model, to show that nothing before it moves.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/reach.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch
from toy_model import toy_config

from architecture import Gemma3Model


def positions_changed(model: Gemma3Model, flip_at: int, seq_len: int = 16) -> list[int]:
    """Changes one input token and lists the output positions whose logits move.

    Args:
        model: The model to probe.
        flip_at: Position of the token to change.
        seq_len: Length of the random input.

    Returns:
        The positions whose logits changed by more than 1e-6.
    """
    torch.manual_seed(1)
    ids = torch.randint(0, 100, (1, seq_len))
    edited = ids.clone()
    edited[0, flip_at] = (edited[0, flip_at] + 1) % 100
    with torch.no_grad():
        a, _ = model(ids)
        b, _ = model(edited)
    moved = (a - b).abs().amax(dim=-1)[0] > 1e-6
    return moved.nonzero().flatten().tolist()


def seeded_model(layer_types: list[str]) -> Gemma3Model:
    """A toy model with seed 0.

    Args:
        layer_types: One entry per layer.

    Returns:
        The model in eval mode.
    """
    torch.manual_seed(0)
    return Gemma3Model(toy_config(layer_types)).eval()


def main() -> None:
    """Prints the reach of token 0 for three stacks and the causality check."""
    for layers in (["sliding_attention"], ["sliding_attention"] * 2, ["full_attention"]):
        print(f"{str(layers):50s} change token 0 -> moves {positions_changed(seeded_model(layers), 0)}")
    model = seeded_model(["sliding_attention", "full_attention"])
    print("causality: change token 10 -> moves", positions_changed(model, 10))


if __name__ == "__main__":
    main()
