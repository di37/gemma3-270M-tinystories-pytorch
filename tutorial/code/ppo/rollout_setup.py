"""A 4-prompt PPO rollout from the chain's SFT and reward models (shared by two PPO-chapter scripts).

``detach_demo.py`` and ``grad_clip_demo.py`` import ``chain_rollout``: it builds a ``PPOTrainer`` on the
CPU from ``runs/tutorial/<size>/sft/sft_model.pt`` and ``.../reward_model/reward_model.pt`` with the
preset's PPO config, samples one rollout of 4 prompts with seed 0, and multiplies the reward-model scores
by ``scale`` before the advantages are computed (to pretend the reward model scores on a larger scale).
"""

import torch
from tutorial_lib import config_file, require, stage_output

from alignment.cli import parse_stage_args
from alignment.rl.ppo import prepare_advantages
from alignment.trainers.ppo import PPOTrainer
from core.config import load_json_config
from core.runtime import Runtime


def chain_rollout(size: str, scale: float) -> tuple[PPOTrainer, dict]:
    """One rollout with the reward-model scores multiplied by ``scale``.

    Args:
        size: The size preset whose chain files are used.
        scale: Factor applied to the scores.

    Returns:
        ``(trainer, rollout with advantages and returns)``.
    """
    args = parse_stage_args("ppo", "demo", [
        "--config", config_file(size, "ppo_config"), "--model_config", config_file(size, "model_config"),
        "--sft", str(require(stage_output(size, "sft"))),
        "--reward_model", str(require(stage_output(size, "reward_model"))), "--limit", "8"])
    cfg = load_json_config(args.config)
    torch.manual_seed(0)
    trainer = PPOTrainer(args, cfg, Runtime.resolve("cpu"))
    rollout, _, _ = trainer.collect_rollout(trainer.prompts[:4])
    return trainer, prepare_advantages({**rollout, "scores": rollout["scores"] * scale}, cfg)
