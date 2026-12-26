"""``SFTTrainer``: supervised fine-tuning of the pre-trained model on prompt -> story pairs."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterator

import tiktoken
import torch

from alignment.cli import capped
from alignment.data.instruct import data_file, get_tokenizer, load_records
from alignment.data.sft import Example, collate_sft, count_response_tokens, encode_examples, iterate_batches, sft_loss
from alignment.models.checkpoints import load_pretrained, save_lm
from alignment.trainers.base import BaseTrainer
from core.run_logger import RunLogger
from core.runtime import Runtime

PRINT_EVERY = 10


class SFTTrainer(BaseTrainer):
    """Trains the whole model on response tokens only (prompt and padding are masked out).

    Attributes:
        model: The language model, initialised from the pre-trained weights.
        model_config: Its shape (stored in the checkpoint).
        train_set: Training examples.
        valid_set: Held-out examples for the eval loss.
        history: ``[{"step", "eval_loss"}, ...]`` of the evaluations during training.
        eval_before: Eval loss of the pre-trained model.
    """

    project = "gemma3-sft"
    print_every = PRINT_EVERY
    evaluates = True

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Loads the pre-trained model and the examples.

        Args:
            args: Parsed arguments (``init``, ``model_config``, ``train_file``, ``valid_file``, ...).
            cfg: SFT config.
            runtime: Device and precision.
        """
        super().__init__(args, cfg, runtime)
        model, self.model_config = load_pretrained(args.init, args.model_config)
        self.model = model.to(runtime.device)
        print(f"[model] {sum(p.numel() for p in self.model.parameters()) / 1e6:.1f}M parameters from {args.init}")
        # a tiny test model may have a short context
        max_len = min(cfg["max_len"], self.model_config["context_length"])
        self.train_set, self.valid_set = self._load_examples(get_tokenizer(), max_len)
        self.history: list[dict] = []
        self.eval_before: float | None = None
        self._tokens, self._start = 0, 0.0

    def _load_examples(self, enc: tiktoken.Encoding, max_len: int) -> tuple[list[Example], list[Example]]:
        """Train and eval examples; examples longer than ``max_len`` are dropped (and counted)."""
        train_path = data_file(self.args.train_file or self.cfg["train_file"], "train")
        valid_path = data_file(self.args.valid_file or self.cfg["valid_file"], "valid")
        n_train = capped(self.cfg["num_train_examples"], self.args.limit)
        n_eval = capped(self.cfg["num_eval_examples"], self.args.limit)
        train, dropped_t = encode_examples(enc, load_records(train_path, limit=n_train), max_len)
        valid, dropped_v = encode_examples(enc, load_records(valid_path, limit=n_eval), max_len)
        print(f"[data] train {len(train)} examples ({dropped_t} longer than {max_len} tokens dropped), "
              f"eval {len(valid)} ({dropped_v} dropped)")
        return train, valid

    @torch.no_grad()
    def evaluate(self) -> float:
        """Token-weighted mean response loss over the eval set.

        Returns:
            Mean cross-entropy per response token (prompt and padding excluded).
        """
        self.model.eval()
        total, count = 0.0, 0
        batch_size = self.cfg["batch_size"]
        for start in range(0, len(self.valid_set), batch_size):
            ids, labels = collate_sft(self.valid_set[start:start + batch_size])
            ids, labels = ids.to(self.runtime.device), labels.to(self.runtime.device)
            with self.runtime.autocast():
                logits, _ = self.model(ids)
            n = count_response_tokens(labels)
            total += float(sft_loss(logits, labels)) * n
            count += n
        self.model.train()
        return total / max(count, 1)

    def before_training(self) -> None:
        """Evaluates the pre-trained model, the baseline the SFT eval loss is compared with."""
        self.eval_before = self.evaluate()
        print(f"step 0: eval loss {self.eval_before:.4f} (pre-trained model, before SFT)", flush=True)

    def total_steps(self) -> int:
        """Full batches per epoch times ``epochs``, capped by ``--max_steps``.

        Returns:
            Number of optimizer steps.

        Raises:
            SystemExit: If there is not even one full batch of examples.
        """
        steps_per_epoch = len(self.train_set) // self.cfg["batch_size"]
        return self.capped_steps(steps_per_epoch * self.cfg["epochs"], len(self.train_set), "training examples")

    def setup_optimization(self, total_steps: int) -> None:
        """AdamW with weight decay and the warmup + cosine schedule.

        Args:
            total_steps: Optimizer steps of the run (the schedule length).
        """
        self.adamw_with_schedule(self.model.parameters(), total_steps)
        self._tokens, self._start = 0, time.perf_counter()

    def batches(self) -> Iterator[list[Example]]:
        """Shuffled batches, a fresh order each epoch (fractional epochs round up).

        Returns:
            An iterator over lists of ``batch_size`` examples ``(input_ids, labels)``.
        """
        return iterate_batches(self.train_set, self.cfg["batch_size"], self.cfg["seed"],
                               epochs=math.ceil(self.cfg["epochs"]))

    def train_step(self, step: int, batch: list[Example]) -> tuple[dict, str]:
        """One optimizer update on one batch.

        Args:
            step: 1-based step number.
            batch: ``batch_size`` examples ``(input_ids, labels)``.

        Returns:
            ``(metrics, progress)``: ``{"train_loss", "grad_norm", "lr"}`` and the progress text (loss,
            learning rate, gradient norm before clipping, tokens/s).
        """
        ids, labels = (t.to(self.runtime.device) for t in collate_sft(batch))
        with self.runtime.autocast():
            logits, _ = self.model(ids)
        loss = sft_loss(logits, labels)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"]))
        self.optimizer.step()
        self.scheduler.step()
        loss = float(loss.detach())
        self._tokens += sum(len(x) for x, _ in batch)
        tok_s = self._tokens / (time.perf_counter() - self._start)
        lr = self.scheduler.get_last_lr()[0]
        progress = f"loss {loss:.4f} | lr {lr:.2e} | grad_norm {grad_norm:.2f} | {tok_s:,.0f} tokens/s"
        return {"train_loss": loss, "grad_norm": grad_norm, "lr": lr}, progress

    def evaluate_during_training(self, step: int, run: RunLogger) -> None:
        """Logs and prints the eval loss (and its perplexity).

        Args:
            step: The step that just finished (recorded in ``history``).
            run: The open logger; receives ``eval_loss``.
        """
        eval_loss = self.evaluate()
        self.history.append({"step": step, "eval_loss": eval_loss})
        run.log({"eval_loss": eval_loss}, step=step)
        print(f"step {step}: eval loss {eval_loss:.4f} (perplexity {math.exp(eval_loss):.2f})", flush=True)

    def after_training(self) -> None:
        """Saves the fine-tuned model with its eval history."""
        final = self.history[-1]["eval_loss"]
        save_lm(self.args.out, self.model, self.model_config, eval_loss=final, eval_loss_before=self.eval_before,
                eval_history=self.history, steps=self.total)
        print(f"[saved] {self.args.out} (eval loss {final:.4f}, was {self.eval_before:.4f} before SFT)")
