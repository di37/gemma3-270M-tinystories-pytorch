"""Building models and saving / loading the alignment checkpoints.

::

    data/models/best_model_params.pt  pre-training (02): a bare state_dict, shape from model_config.json
    data/models/sft_model.pt          {"model": state_dict, "model_config": {...}, "eval_loss": ...}
    data/models/reward_model.pt       {"backbone": state_dict, "head": state_dict, "model_config": {...}, ...}
    data/models/ppo_policy.pt         {"model": state_dict, "value_head": state_dict, "model_config": {...}, ...}
    data/models/grpo_policy.pt        {"model": state_dict, "model_config": {...}, ...}

Every file after pre-training carries its model_config, so later stages rebuild the right shape.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from architecture.gemma3 import Gemma3Model
from alignment.models.reward_model import RewardModel
from core.config import load_model_config
from core.io import atomic_torch_save


def build_lm(model_config: dict) -> Gemma3Model:
    """A ``Gemma3Model`` with float32 weights (as pre-training builds it) from a JSON-style config.

    Args:
        model_config: Model shape; its ``"dtype"`` entry (a name) is ignored.

    Returns:
        A freshly initialised model on the CPU.
    """
    return Gemma3Model({**model_config, "dtype": torch.float32})


def json_config(model_config: dict) -> dict:
    """The config as stored in checkpoints: plain JSON types, weights recorded as float32.

    Args:
        model_config: Model shape.

    Returns:
        A new dict with ``"dtype": "float32"``.
    """
    return {**model_config, "dtype": "float32"}


def _load(path: str | os.PathLike, what: str) -> Any:
    """Loads a checkpoint onto the CPU (tensors only, no pickled code).

    Raises:
        SystemExit: If the file does not exist.
    """
    if not Path(path).exists():
        raise SystemExit(f"{what} not found at {path}. Run the previous stage first or pass the path.")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pretrained(path: str | os.PathLike, model_config_path: str | os.PathLike) -> tuple[Gemma3Model, dict]:
    """The pre-trained model from ``02_pre_training.py``.

    Args:
        path: ``best_model_params.pt`` (a bare state dict).
        model_config_path: The model config it was trained with.

    Returns:
        ``(model on the CPU, model_config as stored in later checkpoints)``.

    Raises:
        SystemExit: If the weights file does not exist.
    """
    model_config = load_model_config(model_config_path)
    model = build_lm(model_config)
    model.load_state_dict(_load(path, "pre-trained weights"))
    return model, json_config(model_config)


def load_lm(path: str | os.PathLike, fallback_config_path: str | os.PathLike | None = None,
            what: str = "policy checkpoint") -> tuple[Gemma3Model, dict, dict]:
    """An SFT / PPO / GRPO language model.

    Args:
        path: The checkpoint.
        fallback_config_path: Model config used when the checkpoint carries none.
        what: Name used in the error message.

    Returns:
        ``(model on the CPU, model_config, the full checkpoint dict)``.

    Raises:
        SystemExit: If the checkpoint does not exist.
    """
    ckpt = _load(path, what)
    model_config = ckpt.get("model_config") or load_model_config(fallback_config_path)
    model = build_lm(model_config)
    model.load_state_dict(ckpt["model"])
    return model, model_config, ckpt


def save_lm(path: str | os.PathLike, model: nn.Module, model_config: dict, **extra: Any) -> None:
    """Saves a language model with its config and any extra entries (metrics, value head, step).

    Args:
        path: Destination.
        model: The ``Gemma3Model``.
        model_config: Its shape.
        **extra: Additional checkpoint entries.
    """
    atomic_torch_save({"model": model.state_dict(), "model_config": json_config(model_config), **extra}, path)


def save_reward_model(path: str | os.PathLike, reward_model: RewardModel, model_config: dict, **extra: Any) -> None:
    """Saves the reward model's backbone and head separately, with its config.

    Args:
        path: Destination.
        reward_model: The trained ``RewardModel``.
        model_config: Backbone shape.
        **extra: Additional checkpoint entries.
    """
    atomic_torch_save({"backbone": reward_model.backbone.state_dict(), "head": reward_model.head.state_dict(),
                       "model_config": json_config(model_config), **extra}, path)


def load_reward_model(path: str | os.PathLike) -> RewardModel:
    """Loads a reward model saved by ``save_reward_model``.

    Args:
        path: The checkpoint.

    Returns:
        The reward model on the CPU.

    Raises:
        SystemExit: If the checkpoint does not exist.
    """
    ckpt = _load(path, "reward model")
    reward_model = RewardModel(build_lm(ckpt["model_config"]))
    reward_model.backbone.load_state_dict(ckpt["backbone"])
    reward_model.head.load_state_dict(ckpt["head"])
    return reward_model


def frozen(model: nn.Module) -> nn.Module:
    """Puts a model in eval mode without gradients (reference policy, reward model during RL).

    Args:
        model: Any module; it is changed in place.

    Returns:
        The same module, for chaining.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
