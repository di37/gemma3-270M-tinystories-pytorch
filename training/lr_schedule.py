"""Learning-rate schedule shared by pre-training, SFT and the reward model."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def build_lr_scheduler(optimizer: Optimizer, learning_rate: float, min_lr: float, warmup_steps: int, max_iters: int,
                       gradient_accumulation_steps: int) -> tuple[SequentialLR, int]:
    """Linear warmup, then cosine decay from ``learning_rate`` down to ``min_lr``.

    FIX (two bugs in the original 02_pre_training.py):

    * ``min_lr`` was 5e-4, above ``learning_rate`` (1e-4), so the "decay" raised the LR 5x.
    * ``scheduler.step()`` ran on every micro-batch. The scheduler now counts optimizer updates;
      ``warmup_steps`` and ``max_iters`` keep their meaning in micro-batches (the training loop's
      unit) and are converted here, so the warmup length is unchanged (1000 / 32 -> 32 updates).

    Call ``scheduler.step()`` once per ``optimizer.step()``. SFT and the reward model pass
    ``gradient_accumulation_steps=1``, so their step counts are optimizer updates directly.

    Args:
        optimizer: The optimizer whose learning rate is scheduled (its ``lr`` is the peak).
        learning_rate: Peak learning rate.
        min_lr: Final learning rate; must be below ``learning_rate``.
        warmup_steps: Warmup length in micro-batches.
        max_iters: Run length in micro-batches.
        gradient_accumulation_steps: Micro-batches per optimizer update.

    Returns:
        ``(scheduler, number_of_optimizer_updates)``.

    Raises:
        ValueError: If ``min_lr >= learning_rate``.
    """
    if min_lr >= learning_rate:
        raise ValueError(f"min_lr ({min_lr}) must be below learning_rate ({learning_rate}) for a decaying schedule")
    total_updates = math.ceil(max_iters / gradient_accumulation_steps)
    warmup_updates = max(1, math.ceil(warmup_steps / gradient_accumulation_steps))
    scheduler_warmup = LinearLR(optimizer, total_iters=warmup_updates)  # Implement linear warmup
    scheduler_decay = CosineAnnealingLR(optimizer, T_max=max(1, total_updates - warmup_updates),
                                        eta_min=min_lr)  # Implement lr decay
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_updates])
    return scheduler, total_updates
