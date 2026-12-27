"""``RewardModelTrainer``: Bradley-Terry (or margin ranking) training of the reward model on preference pairs."""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import defaultdict
from collections.abc import Iterator

import tiktoken
import torch

from alignment.cli import capped
from alignment.data.instruct import data_file, get_tokenizer, load_records
from alignment.data.preferences import build_pairs, collate_pairs, encode_pair
from alignment.data.sft import iterate_batches
from alignment.models.checkpoints import load_lm, save_reward_model
from alignment.models.reward_model import DEFAULT_MARGIN, RewardModel, check_loss_settings, pairwise_loss
from alignment.trainers.base import BaseTrainer
from core.run_logger import RunLogger
from core.runtime import Runtime

PRINT_EVERY = 10

Pair = tuple[list[int], list[int], str]   # (chosen ids, rejected ids, rejection kind)


def format_accuracy(acc: dict[str, float]) -> str:
    """Formats held-out accuracies for the progress lines.

    Args:
        acc: Rejection kind (and ``"all"``) -> accuracy in [0, 1].

    Returns:
        ``"all 0.900 | other_story 0.950 | ..."``, three decimals each.
    """
    return " | ".join(f"{k} {v:.3f}" for k, v in acc.items())


class RewardModelTrainer(BaseTrainer):
    """Trains backbone and score head so the chosen story outscores the rejected one.

    Attributes:
        model: The ``RewardModel`` (SFT backbone + fresh head).
        model_config: Backbone shape (stored in the checkpoint).
        train_pairs: Training pairs.
        eval_pairs: Held-out pairs.
        accuracy_before: Held-out accuracy with the untrained head.
        accuracy: Held-out accuracy at the last evaluation.
        loss_name: ``"bradley_terry"`` (default) or ``"margin"`` (config key ``"loss"``).
        margin: Margin of the ranking loss (config key ``"margin"``, default 1.0).
    """

    project = "gemma3-reward-model"
    print_every = PRINT_EVERY
    evaluates = True

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Builds the reward model from the SFT checkpoint and the train / eval pairs.

        Args:
            args: Parsed arguments (``sft``, ``model_config``, ``train_file``, ``valid_file``, ...).
            cfg: Reward-model config.
            runtime: Device and precision.
        """
        super().__init__(args, cfg, runtime)
        self.loss_name, self.margin = cfg.get("loss", "bradley_terry"), cfg.get("margin", DEFAULT_MARGIN)
        check_loss_settings(self.loss_name, self.margin)
        backbone, self.model_config, _ = load_lm(args.sft, args.model_config, what="SFT model",
                                                 dtype=runtime.param_dtype)
        self.model = RewardModel(backbone).to(runtime.device)
        max_len = min(cfg["max_len"], self.model_config["context_length"])
        enc = get_tokenizer()
        self.train_pairs = self._make_pairs(data_file(args.train_file or cfg["train_file"], "train"),
                                            capped(cfg["num_train_pairs"], args.limit), cfg["train_skip"],
                                            cfg["seed"], enc, max_len)
        self.eval_pairs = self._make_pairs(data_file(args.valid_file or cfg["valid_file"], "valid"),
                                           capped(cfg["num_eval_pairs"], args.limit), 0, cfg["seed"] + 1, enc, max_len)
        self.accuracy_before: dict[str, float] = {}
        self.accuracy: dict[str, float] | None = None
        self._tokens, self._start = 0, 0.0

    def _make_pairs(self, path: str | os.PathLike, limit: int, skip: int, seed: int, enc: tiktoken.Encoding,
                    max_len: int) -> list[Pair]:
        """Records -> preference pairs -> token ids; pairs longer than ``max_len`` are dropped."""
        records = load_records(path, limit=limit, skip=skip)
        pairs = build_pairs(records, random.Random(seed), self.cfg["rejection_mix"])
        encoded = [(encode_pair(enc, p, max_len), p["kind"]) for p in pairs]
        kept = [(ids[0], ids[1], kind) for ids, kind in encoded if ids is not None]
        print(f"[data] {path}: {len(kept)} pairs ({len(pairs) - len(kept)} longer than {max_len} tokens dropped)")
        return kept

    def score_pairs(self, items: list[Pair]) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores chosen and rejected sequences of a batch in one forward pass.

        Args:
            items: ``B`` pairs ``(chosen_ids, rejected_ids, kind)``.

        Returns:
            ``(chosen, rejected)``: two float32 tensors of shape ``(B,)``.
        """
        ids, mask = collate_pairs([(c, r) for c, r, _ in items])
        with self.runtime.autocast():
            scores = self.model(ids.to(self.runtime.device), mask.to(self.runtime.device))
        return scores[:len(items)], scores[len(items):]

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Held-out pairwise accuracy (chosen scored above rejected), overall and per rejection type.

        Returns:
            Key -> accuracy in [0, 1], keys sorted (``"all"``, ``"other_story"``, ``"shuffled"``,
            ``"truncated"``, for the kinds present).
        """
        self.model.eval()
        correct, total = defaultdict(int), defaultdict(int)
        batch_size = self.cfg["batch_size"]
        for start in range(0, len(self.eval_pairs), batch_size):
            items = self.eval_pairs[start:start + batch_size]
            chosen, rejected = self.score_pairs(items)
            for (_, _, kind), win in zip(items, (chosen > rejected).tolist(), strict=True):
                for key in (kind, "all"):
                    correct[key] += int(win)
                    total[key] += 1
        self.model.train()
        return {key: correct[key] / total[key] for key in sorted(total)}

    def before_training(self) -> None:
        """Held-out accuracy of the untrained head (about chance)."""
        self.accuracy_before = self.evaluate()
        print(f"step 0: held-out accuracy {format_accuracy(self.accuracy_before)} (untrained head)", flush=True)

    def total_steps(self) -> int:
        """Full batches per epoch times ``epochs``, capped by ``--max_steps``.

        Returns:
            Number of optimizer steps.

        Raises:
            SystemExit: If there is not even one full batch of pairs.
        """
        natural = len(self.train_pairs) // self.cfg["batch_size"] * self.cfg["epochs"]
        return self.capped_steps(natural, len(self.train_pairs), "training pairs")

    def setup_optimization(self, total_steps: int) -> None:
        """AdamW with weight decay and the warmup + cosine schedule.

        Args:
            total_steps: Optimizer steps of the run (the schedule length).
        """
        self.adamw_with_schedule(self.model.parameters(), total_steps)
        self._tokens, self._start = 0, time.perf_counter()

    def batches(self) -> Iterator[list[Pair]]:
        """Shuffled batches of pairs, a fresh order each epoch.

        Returns:
            An iterator over lists of ``batch_size`` pairs.
        """
        return iterate_batches(self.train_pairs, self.cfg["batch_size"], self.cfg["seed"], epochs=self.cfg["epochs"])

    def train_step(self, step: int, batch: list[Pair]) -> tuple[dict, str]:
        """One optimizer update on one batch of pairs.

        Args:
            step: 1-based step number.
            batch: ``batch_size`` pairs ``(chosen_ids, rejected_ids, kind)``.

        Returns:
            ``(metrics, progress)``: ``{"loss", "batch_accuracy"}`` and the progress text (loss, batch
            accuracy, mean score margin, tokens/s).
        """
        chosen, rejected = self.score_pairs(batch)
        loss = pairwise_loss(chosen, rejected, self.loss_name, self.margin)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.clip_gradients(self.model.parameters())
        self.optimizer.step()
        self.scheduler.step()
        self._tokens += sum(len(c) + len(r) for c, r, _ in batch)
        batch_acc = float((chosen > rejected).float().mean())
        loss = float(loss.detach())
        progress = (f"loss {loss:.4f} | batch accuracy {batch_acc:.2f} "
                    f"| margin {float((chosen - rejected).detach().mean()):.3f} "
                    f"| {self._tokens / (time.perf_counter() - self._start):,.0f} tokens/s")
        return {"loss": loss, "batch_accuracy": batch_acc}, progress

    def evaluate_during_training(self, step: int, run: RunLogger) -> None:
        """Logs and prints held-out accuracy per rejection type.

        Args:
            step: The step that just finished.
            run: The open logger; receives ``eval_accuracy_<kind>`` metrics.
        """
        self.accuracy = self.evaluate()
        run.log({f"eval_accuracy_{k}": v for k, v in self.accuracy.items()}, step=step)
        print(f"step {step}: held-out accuracy {format_accuracy(self.accuracy)}", flush=True)

    def after_training(self) -> None:
        """Saves backbone and head with the accuracies."""
        save_reward_model(self.args.out, self.model, self.model_config, accuracy=self.accuracy,
                          accuracy_before=self.accuracy_before, steps=self.total)
        print(f"[saved] {self.args.out} (held-out accuracy {self.accuracy['all']:.3f}, "
              f"was {self.accuracy_before['all']:.3f})")
