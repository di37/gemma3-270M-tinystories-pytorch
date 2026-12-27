"""The dense model against its MoE variants at equal steps, from the runs' own logs (MoE chapter).

Reads Chapter 4's dense log (``runs/tutorial/<size>/pretrain/train_log.jsonl``) and the ``summary.json``
of every MoE run under ``runs/tutorial/<size>/moe/`` (written by ``train_moe.py``). Prints the
validation losses at every evaluation step of the dense run that some MoE run also has (the same
batches and learning rate at each step), then each MoE run's parameters, training speed, router
losses and final expert load.

Run from the repository root::

    .venv/bin/python tutorial/code/moe/compare.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, require, size_parser, stage_dir

import json
import statistics


def dense_val_losses(size: str) -> dict[int, float]:
    """Validation loss of every evaluation in the dense pre-training log.

    Args:
        size: The preset.

    Returns:
        Micro-batch -> validation loss.
    """
    path = require(stage_dir(size, "pretrain") / "train_log.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["epoch"]: r["val_loss"] for r in records if "val_loss" in r and "epoch" in r}


def moe_runs(size: str) -> dict[str, dict]:
    """The summaries of the finished MoE runs of a preset.

    Args:
        size: The preset.

    Returns:
        Run name -> ``summary.json`` contents, sorted by name.

    Raises:
        SystemExit: If no run has finished yet.
    """
    found = {p.parent.name: json.loads(p.read_text()) for p in sorted((RUNS / size / "moe").glob("*/summary.json"))}
    if not found:
        raise SystemExit(f"[moe] no finished run under {RUNS / size / 'moe'}; run train_moe.py first")
    return found


def loss_table(dense: dict[int, float], runs: dict[str, dict]) -> None:
    """Prints the validation losses at the shared evaluation steps.

    Args:
        dense: The dense run's step -> validation loss.
        runs: The MoE summaries.
    """
    curves = {name: {e["epoch"]: e["val_loss"] for e in run["evaluations"]} for name, run in runs.items()}
    steps = sorted(set(dense).intersection(set().union(*curves.values())))
    print("validation loss (cross-entropy) at equal steps ('-': that run has no evaluation there)")
    print(f"{'step':>6} {'dense':>8} " + " ".join(f"{name:>8}" for name in curves))
    for step in steps:
        cells = (f"{curve[step]:8.4f}" if step in curve else f"{'-':>8}" for curve in curves.values())
        print(f"{step:6d} {dense[step]:8.4f} " + " ".join(cells))


def run_table(runs: dict[str, dict]) -> None:
    """Prints each MoE run's size, speed, router losses and final load.

    Args:
        runs: The MoE summaries.
    """
    for name, run in runs.items():
        final = run["final"]
        speeds = [e["train_tokens_per_s"] for e in run["evaluations"][1:]] or [final["train_tokens_per_s"]]
        print(f"{name}: aux_loss_coef {run['moe']['aux_loss_coef']}, z_loss_coef {run['moe']['z_loss_coef']}; "
              f"{run['total_params']:,} parameters ({run['active_params']:,} active); {run['stop_at']} micro-batches "
              f"on {run['device']} in {run['minutes']:.1f} min, "
              f"median {statistics.median(speeds):,.0f} training tokens/s")
        print(f"   final: aux loss {final['aux_loss']:.4f}, z-loss {final['z_loss']:.4f}, "
              f"imbalance per MoE layer {final['imbalance']}")
        for layer, load in enumerate(final["load"]):
            print(f"   MoE layer {layer} load per expert {load}")


def main() -> None:
    """Prints both tables."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    runs = moe_runs(args.size)
    loss_table(dense_val_losses(args.size), runs)
    run_table(runs)


if __name__ == "__main__":
    main()
