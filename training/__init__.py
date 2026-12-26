"""Pre-training of the Gemma 3 model on TinyStories (used by ``02_pre_training.py``).

Exports:
    PreTrainer: the training loop (evaluation, best-model save, accumulation, resume).
    MemmapBatcher: random windows from ``data/processed_datasets/*.bin`` (``get_batch``).
    LossEstimator: mean train / validation loss over random batches (``estimate_loss``).
    TrainingCheckpoint, TrainingState: the resumable ``data/models/training_state.pt``.
    build_lr_scheduler: warmup + cosine schedule, also used by SFT and the reward model.
"""

from training.batching import MemmapBatcher
from training.checkpoint import TRAINING_STATE_PATH, TrainingCheckpoint, TrainingState
from training.loss import LossEstimator
from training.lr_schedule import build_lr_scheduler
from training.pre_trainer import BEST_MODEL_PATH, PreTrainer

__all__ = [
    "BEST_MODEL_PATH", "TRAINING_STATE_PATH", "LossEstimator", "MemmapBatcher", "PreTrainer",
    "TrainingCheckpoint", "TrainingState", "build_lr_scheduler",
]
