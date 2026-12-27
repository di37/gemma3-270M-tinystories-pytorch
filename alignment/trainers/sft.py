"""``SFTTrainer``: supervised fine-tuning of the pre-trained model on prompt -> story pairs."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterator

import tiktoken
import torch

from alignment.cli import capped
from alignment.data.instruct import EOS_ID, data_file, get_tokenizer, load_records
from alignment.data.sft import (
    Example,
    check_curriculum,
    collate_sft,
    count_response_tokens,
    curriculum_batches,
    encode_examples,
    sft_loss,
    split_example,
)
from alignment.evaluation.metrics import match_scores
from alignment.models.checkpoints import load_pretrained, save_lm
from alignment.rl.sampling import generate
from alignment.trainers.base import BaseTrainer
from core.run_logger import RunLogger
from core.runtime import Runtime

PRINT_EVERY = 10
EVAL_MAX_NEW_TOKENS = 128   # default "eval_max_new_tokens" for the exact-match / token-F1 generations


def optional_settings(cfg: dict) -> tuple[str | None, int, int]:
    """Reads and validates the optional SFT keys (absent keys = the original behaviour).

    Args:
        cfg: SFT config.

    Returns:
        ``(curriculum, eval_generate_n, eval_max_new_tokens)``: ``None`` / ``"none"`` / ``"length"``;
        held-out examples to generate for exact match and token F1 (0 = off); their length limit.

    Raises:
        ValueError: If a value is invalid.
    """
    curriculum = cfg.get("curriculum")
    check_curriculum(curriculum)
    n = cfg.get("eval_generate_n", 0)
    max_new = cfg.get("eval_max_new_tokens", EVAL_MAX_NEW_TOKENS)
    if not isinstance(n, int) or n < 0:
        raise ValueError(f"eval_generate_n must be an integer >= 0, got {n!r}")
    if not isinstance(max_new, int) or max_new < 1:
        raise ValueError(f"eval_max_new_tokens must be an integer >= 1, got {max_new!r}")
    return curriculum, n, max_new


class SFTTrainer(BaseTrainer):
    """Trains the whole model on response tokens only (prompt and padding are masked out).

    Attributes:
        model: The language model, initialised from the pre-trained weights.
        model_config: Its shape (stored in the checkpoint).
        train_set: Training examples.
        valid_set: Held-out examples for the eval loss.
        history: ``[{"step", "eval_loss"}, ...]`` of the evaluations during training (plus
            ``exact_match`` and ``token_f1`` when ``eval_generate_n > 0``).
        eval_before: Eval loss of the pre-trained model.
        curriculum: Batch order: ``None`` / ``"none"`` (shuffled) or ``"length"`` (shortest first).
        eval_generate_n: Held-out examples generated at each evaluation for exact match / token F1.
        eval_max_new_tokens: Length limit of those generations.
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
        self.curriculum, self.eval_generate_n, self.eval_max_new_tokens = optional_settings(cfg)
        model, self.model_config = load_pretrained(args.init, args.model_config, dtype=runtime.param_dtype)
        self.model = model.to(runtime.device)
        print(f"[model] {sum(p.numel() for p in self.model.parameters()) / 1e6:.1f}M parameters from {args.init}")
        # a tiny test model may have a short context
        max_len = min(cfg["max_len"], self.model_config["context_length"])
        self.enc = get_tokenizer()
        self.train_set, self.valid_set = self._load_examples(self.enc, max_len)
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

    def _decode(self, ids: list[int]) -> str:
        """Response ids -> text, without a trailing end-of-text."""
        return self.enc.decode(ids[:-1] if ids[-1:] == [EOS_ID] else ids).strip()

    @torch.no_grad()
    def generation_metrics(self) -> dict[str, float] | None:
        """Exact match and token F1 of greedy generations against the gold stories.

        Uses the first ``eval_generate_n`` held-out examples and the alignment sampler with
        temperature 0, so the scores are deterministic and the training RNG is not consumed.

        Returns:
            ``{"exact_match", "token_f1"}``, or ``None`` when ``eval_generate_n`` is 0 (or there are no
            held-out examples).
        """
        pairs = [split_example(ex) for ex in self.valid_set[:self.eval_generate_n]]
        if not pairs:
            return None
        prompts, golds = [p for p, _ in pairs], [self._decode(g) for _, g in pairs]
        room = self.model_config["context_length"] - max(len(p) for p in prompts)
        max_new = min(self.eval_max_new_tokens, room)
        self.model.eval()
        outputs = []
        for start in range(0, len(prompts), self.cfg["batch_size"]):
            outputs += generate(self.model, prompts[start:start + self.cfg["batch_size"]], max_new,
                                temperature=0.0, ctx=self.runtime.autocast())
        self.model.train()
        return match_scores([self._decode(o) for o in outputs], golds)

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
        """Shuffled batches, a fresh order each epoch, or the ``"curriculum"`` order (epochs round up).

        Returns:
            An iterator over lists of ``batch_size`` examples ``(input_ids, labels)``.
        """
        return curriculum_batches(self.train_set, self.cfg["batch_size"], self.cfg["seed"],
                                  epochs=math.ceil(self.cfg["epochs"]), curriculum=self.curriculum)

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
        grad_norm = self.clip_gradients(self.model.parameters())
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
            run: The open logger; receives ``eval_loss`` (and ``eval_exact_match``, ``eval_token_f1``).
        """
        eval_loss = self.evaluate()
        scores = self.generation_metrics()
        self.history.append({"step": step, "eval_loss": eval_loss, **(scores or {})})
        run.log({"eval_loss": eval_loss, **{f"eval_{k}": v for k, v in (scores or {}).items()}}, step=step)
        print(f"step {step}: eval loss {eval_loss:.4f} (perplexity {math.exp(eval_loss):.2f})", flush=True)
        if scores is not None:
            n = min(self.eval_generate_n, len(self.valid_set))
            print(f"step {step}: exact match {scores['exact_match']:.3f} | token F1 {scores['token_f1']:.3f} "
                  f"({n} greedy generations)", flush=True)

    def after_training(self) -> None:
        """Saves the fine-tuned model with its eval history."""
        final = self.history[-1]["eval_loss"]
        save_lm(self.args.out, self.model, self.model_config, eval_loss=final, eval_loss_before=self.eval_before,
                eval_history=self.history, steps=self.total)
        print(f"[saved] {self.args.out} (eval loss {final:.4f}, was {self.eval_before:.4f} before SFT)")
