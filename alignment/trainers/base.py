"""``BaseTrainer``: the loop and plumbing every alignment stage shares.

A stage subclass loads its models and data in ``__init__`` and implements ``total_steps``,
``setup_optimization`` and ``train_step``; it may add ``before_training``, ``evaluate_during_training``,
``save_checkpoint`` and ``after_training``. The base class provides the rest::

    from_args:  config + runtime (prints [runtime]) + seed, then the subclass __init__
    fit:        before_training -> RunLogger -> train -> after_training
    train:      for each step: train_step -> log -> progress line -> eval? -> save?
"""

from __future__ import annotations

import argparse
import functools
import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar

import torch

from alignment.cli import capped, load_stage
from core.precision import clip_grad_norm_
from core.run_logger import RunLogger
from core.runtime import Runtime, seed_everything
from training.lr_schedule import build_lr_scheduler

ADAMW_BETAS = (0.9, 0.95)
WARMUP_FRACTION_CAP = 10   # short runs warm up for at most a tenth of their steps, so they still decay


class BaseTrainer(ABC):
    """Shared setup, optimizer helpers and step loop of SFT, reward model, PPO and GRPO.

    Attributes:
        project: W&B project name (class constant).
        print_every: Progress line on step 1 and every ``print_every`` steps (class constant).
        evaluates: Call ``evaluate_during_training`` every ``cfg["eval_interval"]`` steps (class constant).
        saves_periodically: Call ``save_checkpoint`` every ``cfg["save_every"]`` steps (class constant).
        args: Parsed command-line arguments.
        cfg: Stage config (``config/<stage>_config.json`` without ``_notes``).
        runtime: Device and precision (``cfg["precision"]``, read by ``alignment.cli.load_stage``).
        optimizer: Created by ``setup_optimization``; a ``MasterWeightOptimizer`` (fp32 master copy of
            the bf16 weights) with ``"precision": "bf16_master"``.
        scheduler: Learning-rate scheduler, if the stage uses one.
        total: Number of steps of the run, known once ``train`` starts.
    """

    project: ClassVar[str]
    print_every: ClassVar[int] = 1
    evaluates: ClassVar[bool] = False            # needs cfg["eval_interval"]
    saves_periodically: ClassVar[bool] = False   # needs cfg["save_every"]

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Stores the run settings; subclasses load their models and data after calling this.

        Args:
            args: Parsed command-line arguments.
            cfg: Stage config.
            runtime: Device and precision.
        """
        self.args = args
        self.cfg = cfg
        self.runtime = runtime
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler = None
        self.total = 0

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> BaseTrainer:
        """Loads the config, resolves the runtime, seeds every RNG, then builds the trainer.

        Args:
            args: Parsed command-line arguments (see ``alignment.cli``).

        Returns:
            The trainer, with its models and data loaded.
        """
        cfg, runtime = load_stage(args)
        seed_everything(cfg["seed"])
        return cls(args, cfg, runtime)

    # ---------- template ----------

    def fit(self) -> None:
        """Runs the whole stage: the pre-training checks, the logged loop, the final save."""
        self.before_training()
        with RunLogger(backend=self.cfg["logger"], project=self.project, config=self.cfg,
                       log_path=self.cfg["log_path"]) as run:
            self.train(run)
        self.after_training()

    def train(self, run: RunLogger) -> None:
        """The step loop: train, log, report progress, evaluate and save at their intervals.

        Args:
            run: The open logger.
        """
        self.total = self.total_steps()
        self.setup_optimization(self.total)
        for step, batch in zip(range(1, self.total + 1), self.batches(), strict=False):
            logged, progress = self.train_step(step, batch)
            run.log(logged, step=step)
            if step % self.print_every == 0 or step == 1:
                print(f"step {step}/{self.total} | {progress}", flush=True)
            if self.evaluates and self._at_interval(step, "eval_interval"):
                self.evaluate_during_training(step, run)
            if self.saves_periodically and self._at_interval(step, "save_every"):
                self.save_checkpoint(step)

    def _at_interval(self, step: int, key: str) -> bool:
        """Whether ``step`` is a multiple of ``cfg[key]`` or the last step.

        Raises:
            KeyError: If the stage config has no ``key``.
        """
        return step % self.cfg[key] == 0 or step == self.total

    # ---------- stage hooks ----------

    @abstractmethod
    def total_steps(self) -> int:
        """Number of optimizer steps of the run (respecting ``--max_steps``)."""

    @abstractmethod
    def setup_optimization(self, total_steps: int) -> None:
        """Creates ``self.optimizer`` (and ``self.scheduler`` if the stage has one).

        Args:
            total_steps: Optimizer steps of the run (from ``total_steps()``), for the schedule length.
        """

    @abstractmethod
    def train_step(self, step: int, batch: Any) -> tuple[dict[str, Any], str]:
        """One optimizer step.

        Args:
            step: 1-based step number.
            batch: The step's item from ``batches()``.

        Returns:
            ``(metrics to log, progress text after "step i/n | ")``.
        """

    def batches(self) -> Iterable[Any]:
        """One item per step; the default (RL stages) yields ``None`` forever.

        Returns:
            An iterable that ``train`` zips with the step numbers; each item is passed to ``train_step``.
        """
        return itertools.repeat(None)

    def before_training(self) -> None:  # noqa: B027 (optional hook, empty by default)
        """Runs before the logger opens (e.g. a baseline evaluation)."""

    def evaluate_during_training(self, step: int, run: RunLogger) -> None:  # noqa: B027 (optional hook, empty by default)
        """Runs every ``cfg["eval_interval"]`` steps and at the last step (stages with ``evaluates``).

        Args:
            step: The step that just finished.
            run: The open logger, for the evaluation metrics.
        """

    def save_checkpoint(self, step: int) -> None:  # noqa: B027 (optional hook, empty by default)
        """Runs every ``cfg["save_every"]`` steps and at the last step (stages with ``saves_periodically``).

        Args:
            step: The step that just finished (stored in the checkpoint).
        """

    def after_training(self) -> None:  # noqa: B027 (optional hook, empty by default)
        """Runs after the logger closed (e.g. the final save)."""

    # ---------- helpers ----------

    def adamw(self, params: Iterable | list[dict], lr: float | None = None,
              weight_decay: float = 0.0) -> torch.optim.Optimizer:
        """AdamW with the betas every stage uses (0.9, 0.95), for the run's precision.

        Args:
            params: Parameters or parameter groups.
            lr: Learning rate (default: ``cfg["learning_rate"]``).
            weight_decay: Decoupled weight decay.

        Returns:
            ``torch.optim.AdamW``, or a ``MasterWeightOptimizer`` around it with ``"bf16_master"``.
        """
        lr = self.cfg["learning_rate"] if lr is None else lr
        adamw = functools.partial(torch.optim.AdamW, lr=lr, betas=ADAMW_BETAS, weight_decay=weight_decay)
        return self.runtime.build_optimizer(params, adamw)

    def clip_gradients(self, params: Iterable[torch.Tensor]) -> float:
        """Clips the gradients to ``cfg["grad_clip"]`` (on the fp32 master gradients with ``"bf16_master"``).

        Args:
            params: The parameters being optimised by ``self.optimizer``.

        Returns:
            The total gradient norm before clipping.
        """
        return float(clip_grad_norm_(self.optimizer, params, self.cfg["grad_clip"]))

    def adamw_with_schedule(self, params: Iterable, total_steps: int) -> None:
        """Sets ``self.optimizer`` and a warmup + cosine ``self.scheduler`` (SFT, reward model).

        The warmup is ``cfg["warmup_steps"]`` but at most a tenth of the run, so short smoke runs
        still decay towards ``cfg["min_lr"]``.

        Args:
            params: Parameters to optimise.
            total_steps: Optimizer steps of the run.
        """
        self.optimizer = self.adamw(params, weight_decay=self.cfg["weight_decay"])
        warmup = min(self.cfg["warmup_steps"], max(1, total_steps // WARMUP_FRACTION_CAP))
        self.scheduler, _ = build_lr_scheduler(self.optimizer, self.cfg["learning_rate"], self.cfg["min_lr"], warmup,
                                               total_steps, 1)

    def capped_steps(self, natural: int, available: int, what: str) -> int:
        """``natural`` steps, capped by ``--max_steps``; at least one is required.

        Args:
            natural: Steps implied by the data and the config.
            available: Number of training items (for the error message).
            what: Name of the items (for the error message).

        Returns:
            The step count.

        Raises:
            SystemExit: If there is not even one full batch.
        """
        total = capped(natural, self.args.max_steps)
        if total < 1:
            raise SystemExit(f"need at least batch_size={self.cfg['batch_size']} {what}, got {available}")
        return total
