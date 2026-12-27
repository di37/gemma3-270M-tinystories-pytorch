"""Loading any checkpoint the pipeline writes as a ``Gemma3Model``, whatever stage wrote it.

The three file layouts (see ``alignment/models/checkpoints.py``) are told apart by their keys:

    state_dict  best_model_params.pt (02): a bare state dict; the shape comes from --model_config
    lm          sft_model.pt, ppo_policy.pt, grpo_policy.pt (04, 06, 07) and training_state.pt (02):
                {"model": state_dict, "model_config": {...} (not in training_state.pt), ...}
    reward      reward_model.pt (05): {"backbone": ..., "head": ...}; the backbone is used

Loading itself goes through the alignment loaders, so a format change there is picked up here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from alignment.models.checkpoints import json_config, load_lm, load_pretrained, load_reward_model
from core.config import MODEL_CONFIG_PATH

KIND_DESCRIPTIONS = {
    "state_dict": "pre-trained weights (02)",
    "lm": "language-model checkpoint (04 / 06 / 07)",
    "reward": "reward-model backbone (05; its output head was not trained by 05)",
}


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A model read from disk, with what it is.

    Attributes:
        model: The ``Gemma3Model`` on the CPU, in eval mode.
        model_config: Its shape, as stored in checkpoints.
        kind: ``"state_dict"``, ``"lm"`` or ``"reward"`` (keys of ``KIND_DESCRIPTIONS``).
        path: The file it came from.
    """

    model: nn.Module
    model_config: dict
    kind: str
    path: Path

    def describe(self) -> str:
        """The ``[checkpoint]`` line the tools print.

        Returns:
            ``"[checkpoint] <path>: <kind description>, <n> parameters"``.
        """
        n_params = sum(p.numel() for p in self.model.parameters())
        return f"[checkpoint] {self.path}: {KIND_DESCRIPTIONS[self.kind]}, {n_params:,} parameters"


def _peek(path: Path) -> Any:
    """Reads a checkpoint's top level cheaply (memory-mapped where the file format allows it)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, TypeError):  # legacy (non-zip) files cannot be memory-mapped; torch < 2.1 has no mmap
        return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint_kind(path: str | os.PathLike) -> str:
    """Tells which stage's layout a checkpoint file has.

    Args:
        path: The checkpoint.

    Returns:
        ``"state_dict"``, ``"lm"`` or ``"reward"``.

    Raises:
        SystemExit: If the file does not exist or is not a model checkpoint.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"checkpoint not found at {path}. Run the stage that writes it first or pass the path.")
    contents = _peek(path)
    if isinstance(contents, dict) and isinstance(contents.get("model"), dict):
        return "lm"
    if isinstance(contents, dict) and {"backbone", "head"} <= contents.keys():
        return "reward"
    if isinstance(contents, dict) and contents and all(isinstance(v, torch.Tensor) for v in contents.values()):
        return "state_dict"
    raise SystemExit(f"{path} is not a checkpoint this repository writes (expected a state dict, "
                     "an SFT/PPO/GRPO checkpoint or a reward model)")


def load_checkpoint(path: str | os.PathLike,
                    model_config_path: str | os.PathLike = MODEL_CONFIG_PATH) -> LoadedCheckpoint:
    """Loads any checkpoint as a language model on the CPU, in eval mode.

    Args:
        path: The checkpoint.
        model_config_path: Model shape for files that do not carry their own (``best_model_params.pt``,
            ``training_state.pt``).

    Returns:
        The model, its config and the checkpoint kind.

    Raises:
        SystemExit: If the file does not exist or is not a model checkpoint.
    """
    kind = checkpoint_kind(path)
    if kind == "state_dict":
        model, model_config = load_pretrained(path, model_config_path)
    elif kind == "lm":
        model, model_config, _ = load_lm(path, fallback_config_path=model_config_path, what="checkpoint")
    else:
        reward_model = load_reward_model(path)
        model, model_config = reward_model.backbone, json_config(reward_model.backbone.cfg)
    return LoadedCheckpoint(model=model.eval(), model_config=model_config, kind=kind, path=Path(path))
