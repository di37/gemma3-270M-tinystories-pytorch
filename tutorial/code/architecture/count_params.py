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
from tutorial_lib import config_file, meta_model, size_parser

from architecture import load_model_config

DEFAULT_SIZE = "full"                 # the shipped 270M shape, whatever $SIZE says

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



def main() -> None:
    """Prints the parameter count of every group and the total."""
    size = size_parser(__doc__.splitlines()[0], device=False, default=DEFAULT_SIZE).parse_args().size
    model = meta_model(load_model_config(config_file(size, "model_config")))   # shapes only, no memory
    groups = dict.fromkeys(GROUPS, 0)
    for name, p in model.named_parameters():
        groups[group_of(name)] += p.numel()
    total = sum(p.numel() for p in model.parameters())
    for key, n in groups.items():
        print(f"{key:24s} {n:>12,d}  {100 * n / total:5.1f}%")
    print(f"{'total':24s} {total:>12,d}")


if __name__ == "__main__":
    main()
