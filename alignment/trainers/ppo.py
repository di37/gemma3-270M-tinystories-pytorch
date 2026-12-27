"""``PPOTrainer``: RLHF with PPO, a value head and a per-token KL penalty against the SFT model."""

from __future__ import annotations

import argparse
import time

import torch

from alignment.models.checkpoints import save_lm
from alignment.models.policy import PolicyWithValue
from alignment.rl.entropy import entropy_coef
from alignment.rl.masked import masked_mean
from alignment.rl.ppo import ppo_update, prepare_advantages
from alignment.rl.rollout import (
    eos_rate,
    reward_scores,
    sample_batch,
    sampling_settings,
    select_prompts,
    sequence_logprobs,
    token_logprobs,
)
from alignment.rl.setup import RLModels, load_prompts
from alignment.trainers.base import BaseTrainer
from core.runtime import Runtime


class PPOTrainer(BaseTrainer):
    """Each step: sample, score, shape rewards with the KL penalty, GAE, ``ppo_epochs`` clipped updates.

    Attributes:
        models: Policy LM, frozen reference and frozen reward model.
        policy: The policy LM with its value head.
        prompts: The prompt pool, cycled in order.
        entropy_coef: Weight of the optional entropy bonus (config key ``"entropy_coef"``, default 0).
    """

    project = "gemma3-ppo"
    saves_periodically = True

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Loads the models, adds the value head and reads the prompts.

        Args:
            args: Parsed arguments (``sft``, ``reward_model``, ``out``, ``train_file``, ...).
            cfg: PPO config.
            runtime: Device and precision.
        """
        super().__init__(args, cfg, runtime)
        self.entropy_coef = entropy_coef(cfg)   # validated before the models load
        self.models = RLModels.load(args, runtime.device, runtime.param_dtype)
        self.policy = PolicyWithValue(self.models.policy).to(runtime.device)
        self.prompts = load_prompts(args, cfg, self.models.model_config["context_length"])

    def total_steps(self) -> int:
        """Number of RL steps of the run.

        Returns:
            ``--max_steps`` if given (and non-zero), else the config's ``max_steps``.
        """
        return self.args.max_steps or self.cfg["max_steps"]

    def setup_optimization(self, total_steps: int) -> None:
        """AdamW with a small learning rate for the LM and a larger one for the fresh value head.

        Args:
            total_steps: Unused; PPO has no learning-rate schedule.
        """
        self.optimizer = self.adamw([{"params": self.policy.lm.parameters(), "lr": self.cfg["learning_rate"]},
                                     {"params": self.policy.value_head.parameters(), "lr": self.cfg["value_lr"]}])

    @torch.no_grad()
    def collect_rollout(self, prompts: list[list[int]]) -> tuple[dict, list[list[int]], dict]:
        """Samples responses, then records everything PPO needs from the models as they are *now*.

        Args:
            prompts: This step's prompts.

        Returns:
            ``(rollout, responses, generation stats)``; the rollout holds the packed batch plus
            ``old_logprobs``, ``old_values``, ``ref_logprobs`` and ``scores``.
        """
        ctx = self.runtime.autocast()
        batch, responses, gen = sample_batch(self.policy.lm, prompts, sampling_settings(self.cfg),
                                             self.runtime.device, ctx)
        ids = batch["input_ids"]
        with ctx:
            logits, values = self.policy(ids)
        rollout = {
            **batch,
            "old_logprobs": token_logprobs(logits, ids),
            "old_values": values[:, :-1].float(),       # value of the state before each action
            "ref_logprobs": sequence_logprobs(self.models.reference, ids, ctx),
            "scores": reward_scores(self.models.reward_model, batch, ctx),
        }
        return rollout, responses, gen

    def train_step(self, step: int, batch: None) -> tuple[dict, str]:
        """One rollout batch and its ``ppo_epochs`` PPO updates.

        Args:
            step: 1-based step number; selects the step's ``batch_size`` prompts from the pool.
            batch: Unused (``None``); RL stages pick their prompts from ``step``.

        Returns:
            ``(metrics, progress)``: the logged metrics (``reward``, ``kl``, ``eos_rate``,
            ``mean_token_reward``, the update's losses and ``clipfrac`` / ``approx_kl``, generation stats,
            ``step_seconds``) and the text after ``"step i/n | "``.
        """
        start = time.perf_counter()
        prompts = select_prompts(self.prompts, step - 1, self.cfg["batch_size"])
        rollout, responses, gen = self.collect_rollout(prompts)
        rollout = prepare_advantages(rollout, self.cfg)
        update = ppo_update(self.policy, self.optimizer, rollout, self.cfg, self.runtime.autocast())
        mask = rollout["action_mask"]
        kl = ((rollout["old_logprobs"] - rollout["ref_logprobs"]) * mask).sum(dim=1).mean()   # per response
        m = {"reward": float(rollout["scores"].mean()), "kl": float(kl), "eos_rate": eos_rate(responses),
             "mean_token_reward": float(masked_mean(rollout["rewards"], mask)), **update, **gen,
             "step_seconds": time.perf_counter() - start}
        progress = (f"reward {m['reward']:+.3f} | kl {m['kl']:.3f} | policy_loss {m['policy_loss']:+.4f} "
                    f"| value_loss {m['value_loss']:.4f} | clipfrac {m['clipfrac']:.3f} | len {m['response_len']:.0f} "
                    f"| eos {m['eos_rate']:.2f} | gen {m['gen_tokens_per_s']:.0f} tokens/s "
                    f"| {m['step_seconds']:.1f}s/step")
        if "entropy" in m:
            progress += f" | entropy {m['entropy']:.3f}"
        return m, progress

    def save_checkpoint(self, step: int) -> None:
        """Saves the policy LM and its value head to ``--out``.

        Args:
            step: The step that just finished (stored in the checkpoint).
        """
        save_lm(self.args.out, self.policy.lm, self.models.model_config,
                value_head=self.policy.value_head.state_dict(), step=step)
        print(f"[saved] {self.args.out} at step {step}", flush=True)
