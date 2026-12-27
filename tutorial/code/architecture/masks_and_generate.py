"""Prints the global and local attention masks and tries generate() on a toy model (architecture chapter).

A 2-layer toy model (one sliding layer with a window of 4, one global layer) on the CPU: the two masks for
8 positions, then ``Gemma3Model.generate`` sampled, greedy (temperature 0) and with an early stop at
``eos_id``, and the alignment stages' batched sampler on the same prompt.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/masks_and_generate.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch
from toy_model import toy_config

from alignment.rl.sampling import generate as batched_generate
from architecture import Gemma3Model


def print_masks(model: Gemma3Model, seq_len: int = 8) -> None:
    """Prints both masks (1 = blocked) and how many positions each row of the local mask sees.

    Args:
        model: The model whose ``_create_masks`` is shown.
        seq_len: Number of positions.
    """
    mask_global, mask_local = model._create_masks(seq_len, "cpu")
    print("mask_global (1 = blocked)\n", mask_global.int())
    print("mask_local  (1 = blocked)\n", mask_local.int())
    print("tokens each row may see, local:", (~mask_local).sum(dim=1).tolist())


def print_generations(model: Gemma3Model) -> None:
    """Generates 5 tokens after the prompt [1, 2, 3] four ways.

    Args:
        model: The toy model.
    """
    prompt = torch.tensor([[1, 2, 3]])
    print("generate, T=1.0:          ", model.generate(prompt, max_new_tokens=5).tolist())
    print("generate, T=0 (greedy):   ", model.generate(prompt, max_new_tokens=5, temperature=0).tolist())
    greedy = model.generate(prompt, max_new_tokens=5, temperature=0)[0, 3:].tolist()
    stopped = model.generate(prompt, max_new_tokens=5, temperature=0, eos_id=greedy[1])
    print(f"generate, T=0, eos_id={greedy[1]}: ", stopped.tolist())
    print("alignment batched, T=0:   ", batched_generate(model, [[1, 2, 3]], max_new_tokens=5, temperature=0))


def main() -> None:
    """Builds the seeded toy model and prints the masks and the generations."""
    torch.manual_seed(0)
    model = Gemma3Model(toy_config(["sliding_attention", "full_attention"])).eval()
    print_masks(model)
    print_generations(model)


if __name__ == "__main__":
    main()
