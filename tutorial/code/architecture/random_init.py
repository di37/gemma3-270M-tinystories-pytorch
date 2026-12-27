"""Saves the size preset's ``Gemma3Model`` with random (untrained) weights (architecture chapter).

The file has the same layout as pre-training's ``best_model_params.pt`` (a bare state dict), so every
tool that reads a pre-trained checkpoint (``visualize_attention.py``, ``sample.py``,
``evaluate_checkpoint.py``) also reads this one when given the preset's ``--model_config``. The
architecture chapter draws attention maps of this untrained model and compares them with the
pre-trained one later.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/random_init.py [--size tiny|small|full]
        [--out runs/tutorial/<size>/architecture/random_init.pt]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, config_file, size_parser

import torch

from architecture import Gemma3Model, load_model_config
from core.io import atomic_torch_save

SEED = 123


def main() -> None:
    """Builds the seeded model on the CPU and writes its state dict."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--out", default=None, help="default: runs/tutorial/<size>/architecture/random_init.pt")
    args = parser.parse_args()
    out = Path(args.out) if args.out else RUNS / args.size / "architecture" / "random_init.pt"
    torch.manual_seed(SEED)
    model = Gemma3Model(load_model_config(config_file(args.size, "model_config"), dtype=torch.float32))
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(model.state_dict(), out)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"wrote {out}: {n_params:,} parameters, seed {SEED}, untrained")


if __name__ == "__main__":
    main()
