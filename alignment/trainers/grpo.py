"""``GRPOTrainer``: RLHF with group-relative advantages and no value head."""

from __future__ import annotations

import argparse
import time

import torch

from alignment.models.checkpoints import save_lm
from alignment.rl.entropy import entropy_coef
from alignment.rl.grpo import group_advantages, grpo_update
from alignment.rl.rollout import (
    eos_rate,
    reward_scores,
    sample_batch,
    sampling_settings,
    select_prompts,
    sequence_logprobs,
)
from alignment.rl.setup import RLModels, load_prompts
from alignment.trainers.base import BaseTrainer
from core.runtime import Runtime


class GRPOTrainer(BaseTrainer):
    """Each step: ``group_size`` samples per prompt, advantages relative to the group, clipped updates.

    Attributes:
        models: Policy LM, frozen reference and frozen reward model.
        model: The policy LM being optimised.
        prompts: The prompt pool, cycled in order.
        entropy_coef: Weight of the optional entropy bonus (config key ``"entropy_coef"``, default 0).
    """

    project = "gemma3-grpo"
    saves_periodically = True

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Loads the models and reads the prompts.

        Args:
            args: Parsed arguments (``sft``, ``reward_model``, ``out``, ``train_file``, ...).
            cfg: GRPO config.
            runtime: Device and precision.
        """
        super().__init__(args, cfg, runtime)
        self.entropy_coef = entropy_coef(cfg)   # validated before the models load
        self.models = RLModels.load(args, runtime.device, runtime.param_dtype)
        self.model = self.models.policy
        self.prompts = load_prompts(args, cfg, self.models.model_config["context_length"])

    def total_steps(self) -> int:
        """Number of RL steps of the run.

        Returns:
            ``--max_steps`` if given (and non-zero), else the config's ``max_steps``.
        """
        return self.args.max_steps or self.cfg["max_steps"]

    def setup_optimization(self, total_steps: int) -> None:
        """AdamW over the policy LM, without weight decay or schedule.

        Args:
            total_steps: Unused; GRPO has no learning-rate schedule.
        """
        self.optimizer = self.adamw(self.model.parameters())

    @torch.no_grad()
    def collect_groups(self, prompts: list[list[int]]) -> tuple[dict, list[list[int]], dict]:
        """``group_size`` samples per prompt (consecutive rows), with log-probs and advantages.

        Args:
            prompts: This step's prompts.

        Returns:
            ``(rollout, responses, generation stats)``.
        """
        ctx = self.runtime.autocast()
        repeated = [p for p in prompts for _ in range(self.cfg["group_size"])]
        batch, responses, gen = sample_batch(self.model, repeated, sampling_settings(self.cfg), self.runtime.device,
                                             ctx)
        scores = reward_scores(self.models.reward_model, batch, ctx)
        rollout = {
            **batch,
            "old_logprobs": sequence_logprobs(self.model, batch["input_ids"], ctx),
            "ref_logprobs": sequence_logprobs(self.models.reference, batch["input_ids"], ctx),
            "scores": scores,
            "advantages": group_advantages(scores, self.cfg["group_size"]),
        }
        return rollout, responses, gen

    def train_step(self, step: int, batch: None) -> tuple[dict, str]:
        """One batch of groups and its ``grpo_epochs`` GRPO updates.

        Args:
            step: 1-based step number; selects the step's ``prompts_per_step`` prompts from the pool.
            batch: Unused (``None``); RL stages pick their prompts from ``step``.

        Returns:
            ``(metrics, progress)``: the logged metrics (``reward``, ``reward_std_in_group``, ``eos_rate``,
            ``loss`` / ``kl`` / ``clipfrac``, generation stats, ``step_seconds``) and the text after
            ``"step i/n | "``.
        """
        start = time.perf_counter()
        prompts = select_prompts(self.prompts, step - 1, self.cfg["prompts_per_step"])
        rollout, responses, gen = self.collect_groups(prompts)
        update = grpo_update(self.model, self.optimizer, rollout, self.cfg, self.runtime.autocast())
        group_size = self.cfg["group_size"]
        group_std = rollout["scores"].view(-1, group_size).std(dim=1).mean() if group_size > 1 else 0.0
        m = {"reward": float(rollout["scores"].mean()), "reward_std_in_group": float(group_std),
             "eos_rate": eos_rate(responses), **update, **gen, "step_seconds": time.perf_counter() - start}
        progress = (f"reward {m['reward']:+.3f} | group std {m['reward_std_in_group']:.3f} "
                    f"| loss {m['loss']:+.4f} | kl {m['kl']:.4f} | clipfrac {m['clipfrac']:.3f} "
                    f"| len {m['response_len']:.0f} | eos {m['eos_rate']:.2f} "
                    f"| gen {m['gen_tokens_per_s']:.0f} tokens/s | {m['step_seconds']:.1f}s/step")
        if "entropy" in m:
            progress += f" | entropy {m['entropy']:.3f}"
        return m, progress

    def save_checkpoint(self, step: int) -> None:
        """Saves the policy LM to ``--out``.

        Args:
            step: The step that just finished (stored in the checkpoint).
        """
        save_lm(self.args.out, self.model, self.models.model_config, step=step)
        print(f"[saved] {self.args.out} at step {step}", flush=True)
