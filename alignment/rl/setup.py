"""Setup shared by the two RL stages (``06_ppo.py``, ``07_grpo.py``).

Every RLHF run needs a prompt pool and three models: the policy being trained, a frozen copy of the
SFT model as the reference for the KL term, and the frozen reward model.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

from alignment.cli import capped
from alignment.data.instruct import data_file, encode_prompt, get_tokenizer, load_records
from alignment.models.checkpoints import frozen, load_lm, load_reward_model


@dataclass(frozen=True)
class RLModels:
    """The models of one RL run, all on the run's device.

    Attributes:
        policy: The language model being optimised (starts as the SFT model).
        reference: Frozen copy of the SFT model, for the KL term.
        reward_model: The frozen reward model.
        model_config: Shape of the policy (stored with its checkpoints).
    """

    policy: nn.Module
    reference: nn.Module
    reward_model: nn.Module
    model_config: dict

    @classmethod
    def load(cls, args: argparse.Namespace, device: str, dtype: torch.dtype = torch.float32) -> RLModels:
        """Loads the SFT model (policy and reference) and the reward model.

        Args:
            args: Parsed arguments with ``sft``, ``reward_model`` and ``model_config``.
            device: Where the models go.
            dtype: Weight dtype of the policy and of the reference (a copy of the initial policy, so the
                KL term starts at zero); bfloat16 in the bf16 precision modes. The reward model stays float32.

        Returns:
            The three models and the model config.
        """
        lm, model_config, _ = load_lm(args.sft, args.model_config, what="SFT model", dtype=dtype)
        reference = frozen(copy.deepcopy(lm)).to(device)
        reward_model = frozen(load_reward_model(args.reward_model)).to(device)
        return cls(policy=lm.to(device), reference=reference, reward_model=reward_model, model_config=model_config)


def load_prompts(args: argparse.Namespace, cfg: dict, context_length: int) -> list[list[int]]:
    """Prompt token lists from the train file, after the slices SFT and the reward model used.

    Prompts too long to leave room for ``max_new_tokens`` in the context are skipped.

    Args:
        args: Parsed arguments with ``train_file`` and ``limit``.
        cfg: Stage config (``train_file``, ``num_prompts``, ``prompt_skip``, ``max_new_tokens``).
        context_length: The policy's context length.

    Returns:
        The prompt pool.

    Raises:
        SystemExit: If no prompt fits.
    """
    path = data_file(args.train_file or cfg["train_file"], "train")
    records = load_records(path, limit=capped(cfg["num_prompts"], args.limit), skip=cfg["prompt_skip"])
    max_prompt = context_length - cfg["max_new_tokens"]
    enc = get_tokenizer()
    prompts = [p for p in (encode_prompt(enc, r) for r in records) if len(p) <= max_prompt]
    if not prompts:
        raise SystemExit(f"no prompt fits: context_length {context_length} - max_new_tokens {cfg['max_new_tokens']}")
    print(f"[data] {len(prompts)} prompts from {path} (skip {cfg['prompt_skip']})")
    return prompts
