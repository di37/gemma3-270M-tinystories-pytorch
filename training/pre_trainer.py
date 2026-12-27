"""The pre-training loop of ``02_pre_training.py``.

One "epoch" here is one micro-batch (the original code's naming). Every ``gradient_accumulation_steps``
micro-batches the accumulated gradients are un-scaled, clipped and applied, and the learning-rate
scheduler advances by one update. Every ``eval_iters`` micro-batches the loop evaluates, keeps the best
weights, and saves the full training state after the next optimizer update (so no partially
accumulated gradient is lost).
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

import torch
from tqdm.auto import tqdm

from architecture.gemma3 import Gemma3Model
from core.config import TrainingConfig
from core.precision import clip_grad_norm_
from core.run_logger import RunLogger
from core.runtime import Runtime
from training.batching import PROCESSED_DIR, MemmapBatcher
from training.checkpoint import TRAINING_STATE_FILE, TrainingCheckpoint, TrainingState
from training.loss import LossEstimator
from training.lr_schedule import build_lr_scheduler

MODELS_DIR = "data/models"                       # default --out_dir of 02_pre_training.py
BEST_MODEL_FILE = "best_model_params.pt"
TRAIN_LOG_FILE = "train_log.jsonl"               # local log when W&B is not configured
BEST_MODEL_PATH = f"{MODELS_DIR}/{BEST_MODEL_FILE}"
TRAIN_LOG_PATH = f"{MODELS_DIR}/{TRAIN_LOG_FILE}"
WANDB_PROJECT = "pretraining-gemma3_270b"
MODEL_INIT_SEED = 123      # weights
DATA_SEED = 42             # batches, set after the model is built
ADAMW_BETAS = (0.9, 0.95)  # beta2 0.95 instead of 0.999
WEIGHT_DECAY = 0.1         # weight decay for regularization
ADAMW_EPS = 1e-9
GRAD_CLIP = 0.5
WATCH_LOG_FREQ = 100


class PreTrainer:
    """Owns the model, optimizer, scheduler and GradScaler of a pre-training run, and the loop.

    Attributes:
        model: The ``Gemma3Model`` being trained.
        config: The training hyper-parameters.
        runtime: Device and precision.
        batcher: Source of training and validation windows.
        estimator: Periodic train / validation loss.
        optimizer: AdamW over all parameters (wrapped in a ``MasterWeightOptimizer`` with
            ``"precision": "bf16_master"``).
        scheduler: Warmup + cosine schedule, stepped once per optimizer update.
        total_updates: Number of optimizer updates in the whole run.
        scaler: GradScaler, enabled only for float16 autocast.
        checkpoint: The resumable state file.
        best_model_path: Where the best weights (a bare state dict) are written.
        log_path: Local JSONL log (W&B is used instead when configured).
        best_val_loss: Lowest validation loss so far.
        train_loss_list: Train loss of each evaluation.
        validation_loss_list: Validation loss of each evaluation.
        start_iter: First micro-batch of this session (``> 0`` after a resume).
        save_pending: Save the full state after the next optimizer update.
    """

    def __init__(self, model: torch.nn.Module, config: TrainingConfig, runtime: Runtime,
                 checkpoint: TrainingCheckpoint | None = None, best_model_path: str = BEST_MODEL_PATH,
                 batcher: MemmapBatcher | None = None, log_path: str = TRAIN_LOG_PATH) -> None:
        """Builds the optimizer, scheduler, scaler and loss estimator around ``model``.

        Args:
            model: The model to train (still on the CPU is fine; ``train`` moves it).
            config: Training hyper-parameters.
            runtime: Device and precision.
            checkpoint: Resumable state file (default ``data/models/training_state.pt``).
            best_model_path: Where to write the best weights.
            batcher: Batch source (default: the ``.bin`` files in ``data/processed_datasets``).
            log_path: Local JSONL log, used when W&B is not configured.
        """
        self.model = model
        self.config = config
        self.runtime = runtime
        self.batcher = batcher or MemmapBatcher(config.block_size, config.batch_size, runtime.device,
                                                runtime.device_type)
        self.estimator = LossEstimator(self.batcher, config.eval_iters, runtime)
        ##PUT IN WEIGHT DECAY, CHANGED BETA2 to 0.95
        adamw = functools.partial(torch.optim.AdamW, lr=config.learning_rate, betas=ADAMW_BETAS,
                                  weight_decay=WEIGHT_DECAY, eps=ADAMW_EPS)
        # ADDED: "precision": "bf16_master" keeps fp32 master weights inside the optimizer (core/precision.py)
        self.optimizer = runtime.build_optimizer(model.parameters(), adamw)
        # FIX: linear warmup then cosine decay to min_lr, stepped once per optimizer update (training/lr_schedule.py)
        self.scheduler, self.total_updates = build_lr_scheduler(
            self.optimizer, config.learning_rate, config.min_lr, config.warmup_steps, config.max_iters,
            config.gradient_accumulation_steps)
        # https://stackoverflow.com/questions/72534859/is-gradscaler-necessary-with-mixed-precision-training-with-pytorch
        # FIX: torch.cuda.amp.GradScaler is deprecated
        self.scaler = torch.amp.GradScaler('cuda', enabled=runtime.uses_grad_scaler)
        self.checkpoint = checkpoint or TrainingCheckpoint()
        self.best_model_path = Path(best_model_path)
        self.log_path = Path(log_path)
        self.best_val_loss = math.inf
        self.train_loss_list: list[float] = []
        self.validation_loss_list: list[float] = []
        self.start_iter = 0          # ADDED (resume): first micro-batch of this session
        self.save_pending = False    # ADDED (resume): save full state after the next optimizer update

    @classmethod
    def from_config(cls, config: TrainingConfig, model_config: dict, runtime: Runtime, **kwargs) -> PreTrainer:
        """Builds a fresh model with the run's seeds, then the trainer.

        The weights are created in ``runtime.param_dtype``: float32 by default (autocast runs the matmuls
        in bfloat16), bfloat16 in the bf16 precision modes. The model config passed in is not modified.

        Args:
            config: Training hyper-parameters.
            model_config: Model shape (``load_model_config()``).
            runtime: Device and precision.
            **kwargs: Passed on to ``PreTrainer.__init__``.

        Returns:
            The trainer.
        """
        torch.manual_seed(MODEL_INIT_SEED)
        model = Gemma3Model({**model_config, "dtype": runtime.param_dtype})  # FIX: float32 weights by default
        # For reproducibility
        torch.set_default_device(runtime.device)
        torch.manual_seed(DATA_SEED)
        return cls(model, config, runtime, **kwargs)

    @classmethod
    def from_dirs(cls, config: TrainingConfig, model_config: dict, runtime: Runtime,
                  out_dir: str | os.PathLike = MODELS_DIR, data_dir: str | os.PathLike = PROCESSED_DIR) -> PreTrainer:
        """Builds the trainer with every file of the run rooted at two directories.

        ``02_pre_training.py`` uses this for ``--out_dir`` and ``--data_dir``. With the defaults the
        files are exactly the ones the constructor defaults to.

        Args:
            config: Training hyper-parameters.
            model_config: Model shape.
            runtime: Device and precision.
            out_dir: Where ``best_model_params.pt``, ``training_state.pt`` and ``train_log.jsonl`` go.
            data_dir: Where ``train.bin`` and ``validation.bin`` are read from.

        Returns:
            The trainer (built by ``from_config``, so with the same seeds).
        """
        out = Path(out_dir)
        batcher = MemmapBatcher(config.block_size, config.batch_size, runtime.device, runtime.device_type,
                                data_dir=str(data_dir))
        return cls.from_config(config, model_config, runtime, checkpoint=TrainingCheckpoint(out / TRAINING_STATE_FILE),
                               best_model_path=str(out / BEST_MODEL_FILE), batcher=batcher,
                               log_path=str(out / TRAIN_LOG_FILE))

    def train(self) -> None:
        """Runs (or resumes) the loop until ``max_iters`` micro-batches, logging as it goes."""
        max_iters = self.config.max_iters
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)   # e.g. a fresh --out_dir
        # FIX: W&B is optional; without a W&B login the run logs to data/models/train_log.jsonl
        with RunLogger(backend=self.config.logger, project=WANDB_PROJECT,
                       config=self.config.logged_hyperparameters(), log_path=self.log_path,
                       resume=self.checkpoint.exists()) as run:
            # Ensure model is on the correct device
            self.model = self.model.to(self.runtime.device)
            self._resume()
            run.watch(self.model, log_freq=WATCH_LOG_FREQ)
            for epoch in tqdm(range(self.start_iter, max_iters), initial=self.start_iter, total=max_iters):
                if epoch % self.config.eval_iters == 0 and epoch != 0:
                    self._evaluate(epoch, run)
                self._micro_step(epoch, run)
                if self._is_update_step(epoch):
                    self._optimizer_update(epoch, run)
            self._finish()

    def _resume(self) -> None:
        """ADDED (resume): continue from the training state if a previous run saved one."""
        state = self.checkpoint.load(self.model, self.optimizer, self.scheduler, self.scaler)
        if state is None:
            return
        self.start_iter = state.epoch + 1
        self.best_val_loss = state.best_val_loss
        self.train_loss_list = list(state.train_loss_list)
        self.validation_loss_list = list(state.validation_loss_list)
        print(f"[resume] continuing at micro-batch {self.start_iter} (best val loss {self.best_val_loss:.4f})")

    def _evaluate(self, epoch: int, run: RunLogger) -> None:
        """Estimates both losses, logs them, and saves the weights when validation improved."""
        losses = self.estimator.estimate_loss(self.model)
        train_loss, val_loss = losses['train'], losses['val']
        current_lr = self.optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        print(f"The current learning rate: {current_lr:.5f}")
        self.train_loss_list.append(float(train_loss))
        self.validation_loss_list.append(float(val_loss))
        run.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
            "best_val_loss": self.best_val_loss,
        }, step=epoch)
        if val_loss < self.best_val_loss:
            self.best_val_loss = float(val_loss)
            torch.save(self.model.state_dict(), self.best_model_path)
            run.log({"best_model_saved_at_epoch": epoch, "best_val_loss": self.best_val_loss}, step=epoch)
        self.save_pending = True

    def _micro_step(self, epoch: int, run: RunLogger) -> None:
        """Forward and backward pass of one micro-batch; gradients accumulate until the next update."""
        # Ensure X and y are on the correct device
        X, y = self.batcher.get_batch("train")
        X, y = X.to(self.runtime.device), y.to(self.runtime.device)
        with self.runtime.autocast():
            logits, loss = self.model(X, y)
            loss = loss / self.config.gradient_accumulation_steps
            self.scaler.scale(loss).backward()
            run.log({"batch_loss": loss.item()}, step=epoch)

    def _is_update_step(self, epoch: int) -> bool:
        """Whether this micro-batch completes an accumulation window (or the run)."""
        return (epoch + 1) % self.config.gradient_accumulation_steps == 0 or epoch + 1 == self.config.max_iters

    def _optimizer_update(self, epoch: int, run: RunLogger) -> None:
        """Un-scales, clips and applies the gradients, advances the schedule, saves state if pending.

        The same calls in every precision mode; with ``"bf16_master"`` the clip and the step act on the
        optimizer's fp32 master copy (the GradScaler is only enabled for float16 autocast, which the bf16
        modes never use).
        """
        self.scaler.unscale_(self.optimizer)  # FIX: clip the real gradients, not fp16-scaled ones (no-op for bf16)
        grad_norm = clip_grad_norm_(self.optimizer, self.model.parameters(), GRAD_CLIP)
        run.log({"grad_norm": grad_norm}, step=epoch)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()  # FIX: once per optimizer update, not per micro-batch
        if self.save_pending:  # ADDED (resume): gradients are zero here, so the saved state is exact
            self._save_state(epoch)
            self.save_pending = False

    def _save_state(self, epoch: int) -> None:
        """Writes the resumable training state as of micro-batch ``epoch``."""
        state = TrainingState(epoch=epoch, best_val_loss=self.best_val_loss,
                              train_loss_list=tuple(self.train_loss_list),
                              validation_loss_list=tuple(self.validation_loss_list))
        self.checkpoint.save(self.model, self.optimizer, self.scheduler, self.scaler, state)

    def _finish(self) -> None:
        """ADDED (resume): marks the run as finished, so running the script again does not re-train."""
        max_iters = self.config.max_iters
        if self.start_iter < max_iters:
            self._save_state(max_iters - 1)
        else:
            print(f"[resume] the run already finished all {max_iters} micro-batches; "
                  f"delete {self.checkpoint.path} to start over")
