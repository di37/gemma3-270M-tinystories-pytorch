"""Times a few micro-batches of the FULL model exactly as ``PreTrainer`` runs them (pre-training chapter).

The same ``TrainingConfig``, ``Runtime`` and ``MemmapBatcher`` as ``02_pre_training.py``: float32 weights,
bf16 autocast on a GPU, real data. Two warm-up micro-batches, then ``--steps`` timed ones. The weights are
random, so the loss is near ln(50257). Needs the token files and, for the full config, a GPU with about
13 GB of free memory (the CPU works too, slowly).

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/time_full.py [--steps 5]
        [--training_config config/training_config.json] [--model_config config/model_config.json]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require

import argparse
import time

import torch

from architecture import Gemma3Model, load_model_config
from core.config import MODEL_CONFIG_PATH, TRAINING_CONFIG_PATH, TrainingConfig
from core.runtime import Runtime
from training import MemmapBatcher


def micro_batch(model: Gemma3Model, batcher: MemmapBatcher, runtime: Runtime, accumulation: int) -> float:
    """One forward and backward pass of one micro-batch, as ``PreTrainer`` does it.

    Args:
        model: The model.
        batcher: Source of training windows.
        runtime: Device and precision.
        accumulation: ``gradient_accumulation_steps`` (the loss is divided by it).

    Returns:
        The undivided loss; ``.item()`` waits for the GPU, so timings are honest.
    """
    x, y = batcher.get_batch("train")
    with runtime.autocast():
        _, loss = model(x, y)
        (loss / accumulation).backward()
    return loss.item()


def main() -> None:
    """Builds the model, times the micro-batches and prints speed (and GPU memory on a Mac)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training_config", default=TRAINING_CONFIG_PATH)
    parser.add_argument("--model_config", default=MODEL_CONFIG_PATH)
    parser.add_argument("--steps", type=int, default=5, help="timed micro-batches")
    args = parser.parse_args()
    require("data/processed_datasets/train.bin")
    config = TrainingConfig.from_json(args.training_config)
    runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                              param_dtype=config.param_dtype)
    model = Gemma3Model(load_model_config(args.model_config, dtype=runtime.param_dtype)).to(runtime.device)
    batcher = MemmapBatcher(config.block_size, config.batch_size, runtime.device, runtime.device_type)
    tokens = config.batch_size * config.block_size
    print(f"device {runtime.device}, autocast {runtime.dtype}, weights {runtime.param_dtype}, "
          f"parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"micro-batch {config.batch_size} x {config.block_size} = {tokens} tokens")
    for _ in range(2):              # warm-up: first calls compile GPU kernels
        micro_batch(model, batcher, runtime, config.gradient_accumulation_steps)
    start = time.perf_counter()
    for _ in range(args.steps):
        loss = micro_batch(model, batcher, runtime, config.gradient_accumulation_steps)
    dt = (time.perf_counter() - start) / args.steps
    print(f"loss {loss:.3f} (ln 50257 = 10.825)")
    print(f"{dt * 1000:.0f} ms per micro-batch, {tokens / dt:,.0f} tokens/s")
    if runtime.device == "mps":
        print(f"GPU memory in use: {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
