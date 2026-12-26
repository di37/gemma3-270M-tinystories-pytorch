import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Building models and saving/loading the alignment checkpoints.
#
#   data/models/best_model_params.pt  pre-training (02): a bare state_dict, shape from model_config.json
#   data/models/sft_model.pt          {"model": state_dict, "model_config": {...}, "eval_loss": ...}
#   data/models/reward_model.pt       {"backbone": state_dict, "head": state_dict, "model_config": {...}, ...}
#   data/models/ppo_policy.pt         {"model": state_dict, "value_head": state_dict, "model_config": {...}, ...}
#   data/models/grpo_policy.pt        {"model": state_dict, "model_config": {...}, ...}
#
# Every file after pre-training carries its model_config, so later stages rebuild the right shape.

import json
from pathlib import Path

import torch

from architecture.gemma3 import Gemma3Model
from alignment.reward_model import RewardModel


def read_model_config(path):
    with open(path) as f:
        return json.load(f)


def build_lm(model_config):
    """A Gemma3Model with float32 weights (as 02_pre_training.py builds it), from a JSON-style config."""
    return Gemma3Model({**model_config, "dtype": torch.float32})


def json_config(model_config):
    """The config as stored in checkpoints: plain JSON types, weights recorded as float32."""
    return {**model_config, "dtype": "float32"}


def save_checkpoint(path, payload):
    """Write to a temporary file, then rename: a crash never leaves a half-written checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load(path, what):
    if not Path(path).exists():
        raise SystemExit(f"{what} not found at {path}. Run the previous stage first or pass the path.")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pretrained(path, model_config_path):
    """The pre-trained model from 02_pre_training.py. Returns (model on CPU, model_config)."""
    model_config = read_model_config(model_config_path)
    model = build_lm(model_config)
    model.load_state_dict(_load(path, "pre-trained weights"))
    return model, json_config(model_config)


def load_lm(path, fallback_config_path=None, what="policy checkpoint"):
    """An SFT/PPO/GRPO language model. Returns (model on CPU, model_config, the full checkpoint dict)."""
    ckpt = _load(path, what)
    model_config = ckpt.get("model_config") or read_model_config(fallback_config_path)
    model = build_lm(model_config)
    model.load_state_dict(ckpt["model"])
    return model, model_config, ckpt


def save_lm(path, model, model_config, **extra):
    save_checkpoint(path, {"model": model.state_dict(), "model_config": json_config(model_config), **extra})


def save_reward_model(path, reward_model, model_config, **extra):
    save_checkpoint(path, {"backbone": reward_model.backbone.state_dict(), "head": reward_model.head.state_dict(),
                           "model_config": json_config(model_config), **extra})


def load_reward_model(path):
    ckpt = _load(path, "reward model")
    reward_model = RewardModel(build_lm(ckpt["model_config"]))
    reward_model.backbone.load_state_dict(ckpt["backbone"])
    reward_model.head.load_state_dict(ckpt["head"])
    return reward_model


def frozen(model):
    """Eval mode, no gradients: for the reference policy and the reward model during RL."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
