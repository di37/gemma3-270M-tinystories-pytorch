"""Checkpoints of every kind the pipeline writes, built from the tiny random model."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from alignment_fixtures import TINY_CONFIG, tiny_model

ROOT = Path(__file__).resolve().parents[1]


def write_model_config(tmp_path):
    """The tiny model config as a JSON file (what --model_config points at)."""
    path = tmp_path / "model_config.json"
    path.write_text(json.dumps(TINY_CONFIG))
    return path


def write_checkpoints(tmp_path, seed=0):
    """``{kind: path}`` for a pre-trained state dict, SFT, PPO, GRPO and reward checkpoints of one model."""
    from alignment.models.checkpoints import save_lm, save_reward_model
    from alignment.models.heads import scalar_head
    from alignment.models.reward_model import RewardModel
    model = tiny_model(seed)
    paths = {name: tmp_path / f"{name}.pt" for name in ("pretrained", "sft", "ppo", "grpo", "reward")}
    torch.save(model.state_dict(), paths["pretrained"])
    save_lm(paths["sft"], model, TINY_CONFIG, eval_loss=1.0)
    save_lm(paths["ppo"], model, TINY_CONFIG, value_head=scalar_head(TINY_CONFIG["emb_dim"]).state_dict(), step=3)
    save_lm(paths["grpo"], model, TINY_CONFIG, step=3)
    save_reward_model(paths["reward"], RewardModel(model), TINY_CONFIG)
    return model, paths


def write_token_files(data_dir, n_tokens=4000, seed=0):
    """Random ``train.bin`` / ``validation.bin`` token files like 01 writes."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split in ("train", "validation"):
        rng.integers(0, 50257, n_tokens, dtype=np.uint16).tofile(data_dir / f"{split}.bin")
    return data_dir


def load_script(name):
    """Imports a root script (e.g. ``sample.py``) as a module, so tests can call its ``main(argv)``."""
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
