"""Total and active parameters of the dense model and its MoE variants, for every size preset (MoE chapter).

For each preset it builds the dense ``Gemma3Model`` and two mixtures with ``moe.build_model``: the one
``train_moe.py`` trains (4 experts, top-2, each expert half as wide as the dense feed-forward, so a
token passes through as many feed-forward weights as in the dense model) and a top-1 variant with full-
width experts. ``count_parameters`` reports all parameters and those one token actually uses.

Run from the repository root::

    .venv/bin/python tutorial/code/moe/count_params.py [--size small]   (default: every preset)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import SIZES, config_file

import argparse

import torch

from core.config import load_model_config
from moe import MoEConfig, build_model, count_parameters


def variants(cfg: dict) -> dict[str, MoEConfig | None]:
    """The models to count.

    Args:
        cfg: The dense model config.

    Returns:
        Label -> MoE settings (``None`` = dense).
    """
    hidden = cfg["hidden_dim"]
    return {"dense": None,
            f"4 experts x {hidden // 2}, top-2": MoEConfig(n_experts=4, top_k=2, expert_hidden_dim=hidden // 2),
            f"8 experts x {hidden}, top-1": MoEConfig(n_experts=8, top_k=1, expert_hidden_dim=hidden)}


def report(size: str) -> None:
    """Prints the counts of one preset.

    Args:
        size: The preset.
    """
    cfg = load_model_config(config_file(size, "model_config"), dtype=torch.float32)
    moe_layers = MoEConfig(n_experts=1).layer_indices(cfg["n_layers"])
    print(f"{size}: {cfg['n_layers']} blocks, MoE in blocks {list(moe_layers)} (every other), "
          f"dense feed-forward {cfg['emb_dim']} -> {cfg['hidden_dim']}")
    for label, moe in variants(cfg).items():
        with torch.device("meta"):                         # shapes only: no memory, no initialisation
            counts = count_parameters(build_model(cfg, moe))
        print(f"  {label:24s} total {counts.total:>13,}   active per token {counts.active:>13,}")


def main() -> None:
    """Prints the counts of the chosen preset, or of every preset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", choices=SIZES, default=None, help="one preset (default: all)")
    args = parser.parse_args()
    for size in [args.size] if args.size else SIZES:
        report(size)


if __name__ == "__main__":
    main()
