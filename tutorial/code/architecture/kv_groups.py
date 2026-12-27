"""Attention and total parameters with one key/value head (as shipped) and with four (architecture chapter).

Builds the full config twice on the ``meta`` device, with ``n_kv_groups`` 1 and 4.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/kv_groups.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from architecture import Gemma3Model, load_model_config


def main() -> None:
    """Prints the attention-projection and total parameter counts for both settings."""
    for groups in (1, 4):
        with torch.device("meta"):
            m = Gemma3Model({**load_model_config(dtype=torch.float32), "n_kv_groups": groups})
        att = sum(p.numel() for n, p in m.named_parameters() if ".att.W_" in n or ".att.out_proj" in n)
        total = sum(p.numel() for p in m.parameters())
        print(f"n_kv_groups={groups}: attention projections {att:,d}, total {total:,d}")


if __name__ == "__main__":
    main()
