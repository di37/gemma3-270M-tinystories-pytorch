"""Counts the full model's parameters by group (architecture chapter, Run it).

Builds a size preset's model (default ``full``, the shape of ``config/model_config.json``) on the ``meta``
device (shapes only, no memory), so it is instant, and prints the embedding, output layer, attention,
feed-forward and RMSNorm parameters.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/count_params.py [--size tiny|small|full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import check_size, config_file

import argparse

import torch

from architecture import Gemma3Model, load_model_config

DEFAULT_SIZE = "full"                 # the shipped 270M shape, as before --size existed

GROUPS = ("tok_emb", "out_head", "attention projections", "feed-forward", "RMSNorm scales")


def group_of(name: str) -> str:
    """The group a parameter belongs to.

    Args:
        name: The parameter's name in ``model.named_parameters()``.

    Returns:
        One of ``GROUPS``; q_norm / k_norm count as RMSNorm scales.
    """
    if "norm" in name:
        return "RMSNorm scales"
    if name.startswith(("tok_emb", "out_head")):
        return name.split(".")[0]
    return "attention projections" if ".att." in name else "feed-forward"


def parse_size() -> str:
    """Reads ``--size`` from the command line.

    Returns:
        The size preset (default ``full``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=check_size, default=DEFAULT_SIZE, help="size preset (default: full)")
    return parser.parse_args().size


def main() -> None:
    """Prints the parameter count of every group and the total."""
    with torch.device("meta"):          # shapes only, no memory, no random init cost
        model = Gemma3Model(load_model_config(config_file(parse_size(), "model_config"), dtype=torch.float32))
    groups = dict.fromkeys(GROUPS, 0)
    for name, p in model.named_parameters():
        groups[group_of(name)] += p.numel()
    total = sum(p.numel() for p in model.parameters())
    for key, n in groups.items():
        print(f"{key:24s} {n:>12,d}  {100 * n / total:5.1f}%")
    print(f"{'total':24s} {total:>12,d}")


if __name__ == "__main__":
    main()
