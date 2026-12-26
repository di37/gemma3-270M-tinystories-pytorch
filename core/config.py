"""Loading the JSON files in ``config/``.

Every config is read when a caller asks for it, never at import time, and every loader returns a new
object, so one stage can never change another stage's settings by mutating a shared dict.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch

MODEL_CONFIG_PATH = "config/model_config.json"
TRAINING_CONFIG_PATH = "config/training_config.json"

# Precision names used in the configs and checkpoints -> torch dtypes.
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def load_json_config(path: str | os.PathLike) -> dict[str, Any]:
    """Reads a JSON config, without its documentation keys.

    Keys that start with ``_`` (such as ``"_notes"``) explain the defaults to the reader and are
    dropped, so they never reach the code or the logs.

    Args:
        path: The JSON file.

    Returns:
        A new dict with the remaining keys, in file order.

    Raises:
        SystemExit: If the file does not exist.
        ValueError: If the file is not a JSON object.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"config file not found: {path}")
    with path.open() as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object, got {type(raw).__name__}")
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def load_model_config(path: str | os.PathLike = MODEL_CONFIG_PATH, dtype: torch.dtype | None = None) -> dict:
    """Reads the model shape (``config/model_config.json``) as the dict ``Gemma3Model`` expects.

    Args:
        path: The model config file.
        dtype: If given, replaces the ``"dtype"`` entry (the file stores a name such as
            ``"bfloat16"``; ``Gemma3Model`` needs a ``torch.dtype`` for its weights).

    Returns:
        A new dict; the caller may change it freely.
    """
    config = load_json_config(path)
    return config if dtype is None else {**config, "dtype": dtype}


@dataclass(frozen=True)
class TrainingConfig:
    """Pre-training hyper-parameters (``config/training_config.json``).

    ``warmup_steps``, ``max_iters`` and ``eval_iters`` count micro-batches, the training loop's unit;
    the scheduler converts them to optimizer updates (see ``training/lr_schedule.py``).

    Attributes:
        learning_rate: Peak learning rate after warmup.
        max_iters: Number of micro-batches in the whole run.
        warmup_steps: Linear warmup length, in micro-batches.
        min_lr: Learning rate at the end of the cosine decay; must be below ``learning_rate``.
        eval_iters: Evaluation interval *and* number of batches per split in each evaluation.
        batch_size: Sequences per micro-batch.
        block_size: Tokens per sequence (the training context).
        gradient_accumulation_steps: Micro-batches per optimizer update.
        device: Preferred CUDA device when one is available (e.g. ``"cuda"``).
        dtype: Autocast dtype on CUDA (``"bfloat16"``; ``"float16"`` without bf16 support).
        ptdtype: Dtype of the stored ("master") weights.
        logger: ``"auto"``, ``"wandb"`` or ``"local"``.
    """

    learning_rate: float
    max_iters: int
    warmup_steps: int
    min_lr: float
    eval_iters: int
    batch_size: int
    block_size: int
    gradient_accumulation_steps: int
    device: str = "cuda"
    dtype: str = "bfloat16"
    ptdtype: str = "float32"
    logger: str = "auto"

    @classmethod
    def from_json(cls, path: str | os.PathLike = TRAINING_CONFIG_PATH) -> TrainingConfig:
        """Reads and validates a training config file.

        Args:
            path: The JSON file.

        Returns:
            The config.

        Raises:
            ValueError: If a key is unknown or a required key is missing.
        """
        values = load_json_config(path)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"{path}: unknown training config keys {unknown}; expected some of {sorted(known)}")
        try:
            return cls(**values)
        except TypeError as err:
            raise ValueError(f"{path}: {err}") from err

    @property
    def param_dtype(self) -> torch.dtype:
        """The ``torch.dtype`` of the master weights (float32 unless ``ptdtype`` says bfloat16)."""
        return {"float32": torch.float32, "bfloat16": torch.bfloat16}[self.ptdtype]

    def logged_hyperparameters(self) -> dict[str, Any]:
        """The settings recorded with every pre-training run (W&B config / first JSONL line).

        Returns:
            A new dict with ``learning_rate``, ``max_iters``, ``warmup_steps``, ``min_lr``, ``eval_iters``,
            ``batch_size`` and ``block_size``, in that order.
        """
        keys = ("learning_rate", "max_iters", "warmup_steps", "min_lr", "eval_iters", "batch_size", "block_size")
        values = asdict(self)
        return {k: values[k] for k in keys}
