"""Every size preset in ``config/sizes/`` side by side: model, parameters and pre-training budget.

Pre-training chapter. Reads ``model_config.json`` and ``training_config.json`` of each folder (yours
too, if you made one), builds the model on PyTorch's ``meta`` device (shapes only, no memory) to count
its parameters, and prints one line per preset: layers, width, parameters, tokens per micro-batch and
per optimizer update, micro-batches and updates, total tokens (also as a share of ``train.bin``), the
learning rates, and the memory of weights, gradients and AdamW states at 16 bytes per parameter
(activations not included).

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/presets.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import math

import torch

from architecture import Gemma3Model, load_model_config
from core.config import TrainingConfig
from core.precision import BYTES_PER_PARAMETER, DEFAULT_PRECISION

SIZES_DIR = Path("config/sizes")
TRAIN_TOKENS = 473_992_236          # tokens in train.bin (data chapter)


def count_parameters(model_config: dict) -> int:
    """Builds the model on the ``meta`` device and counts its parameters.

    Args:
        model_config: A preset's model shape.

    Returns:
        The number of parameters.
    """
    with torch.device("meta"):     # no memory is allocated, only shapes
        model = Gemma3Model({**model_config, "dtype": torch.float32})
    return sum(p.numel() for p in model.parameters())


def preset_line(folder: Path) -> str:
    """One formatted line describing a preset.

    Args:
        folder: ``config/sizes/<name>``.

    Returns:
        The line.
    """
    model_config = load_model_config(folder / "model_config.json")
    t = TrainingConfig.from_json(folder / "training_config.json")
    params = count_parameters(model_config)
    per_micro = t.batch_size * t.block_size
    updates = math.ceil(t.max_iters / t.gradient_accumulation_steps)
    total = t.max_iters * per_micro
    memory = params * BYTES_PER_PARAMETER[DEFAULT_PRECISION].total / 1e9
    return (f"{folder.name:<8}{model_config['n_layers']:>7}{model_config['emb_dim']:>5}{params / 1e6:>8.1f}M"
            f"{per_micro:>8,}{per_micro * t.gradient_accumulation_steps:>10,}{t.max_iters:>9,}{updates:>8,}"
            f"{total / 1e6:>8.1f}M{total / TRAIN_TOKENS:>9.2%}  {t.learning_rate:g} -> {t.min_lr:g}"
            f"{memory:>8.2f} GB")


def main() -> None:
    """Prints the header and one line per preset folder."""
    print(f"{'preset':<8}{'layers':>7}{'emb':>5}{'params':>9}{'tok/mb':>8}{'tok/upd':>10}{'micro':>9}"
          f"{'updates':>8}{'tokens':>9}{'of data':>9}  {'lr':<14}{'16 B/param':>11}")
    for folder in sorted(SIZES_DIR.iterdir()):
        if (folder / "training_config.json").exists():
            print(preset_line(folder))


if __name__ == "__main__":
    main()
