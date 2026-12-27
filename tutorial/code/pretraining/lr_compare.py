"""The shipped learning-rate schedule against the original one, update by update (pre-training chapter).

Shipped: ``build_lr_scheduler`` (warmup then cosine to 1e-5), stepped once per optimizer update.
Original: warmup then cosine with ``min_lr`` 5e-4, stepped on every micro-batch, so it rose fivefold.

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/lr_compare.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from training.lr_schedule import build_lr_scheduler

MAX_ITERS, WARMUP, ACCUM = 150_000, 1000, 32
SHOWN_UPDATES = (0, 1, 16, 31, 32, 100, 1000, 2344, 3500, 4687)


def new_optimizer() -> torch.optim.Optimizer:
    """AdamW over one dummy weight, peak learning rate 1e-4.

    Returns:
        The optimizer.
    """
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)


def record(opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler, steps: int) -> list[float]:
    """The learning rate before each of ``steps`` scheduler steps.

    Args:
        opt: The optimizer.
        sched: Its scheduler.
        steps: How many steps to take.

    Returns:
        One learning rate per step.
    """
    rates = []
    for _ in range(steps):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return rates


def main() -> None:
    """Prints both schedules at a few optimizer updates and their maxima."""
    opt = new_optimizer()
    sched, total_updates = build_lr_scheduler(opt, 1e-4, 1e-5, WARMUP, MAX_ITERS, ACCUM)
    shipped = record(opt, sched, total_updates)
    opt = new_optimizer()
    original_sched = SequentialLR(opt, schedulers=[LinearLR(opt, total_iters=WARMUP),
                                                   CosineAnnealingLR(opt, T_max=MAX_ITERS - WARMUP, eta_min=5e-4)],
                                  milestones=[WARMUP])
    original = record(opt, original_sched, MAX_ITERS)
    print(f"optimizer updates: {total_updates}")
    print(f"{'update':>6} {'micro-batch':>11} {'shipped LR':>11} {'original LR':>12}")
    for u in SHOWN_UPDATES:
        print(f"{u:>6} {u * ACCUM:>11} {shipped[u]:>11.2e} {original[u * ACCUM]:>12.2e}")
    print(f"max shipped LR {max(shipped):.2e}; max original LR {max(original):.2e}")


if __name__ == "__main__":
    main()
