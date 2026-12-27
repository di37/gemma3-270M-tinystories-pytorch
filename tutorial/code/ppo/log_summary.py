"""Averages a PPO or GRPO log over windows of steps, so trends show through the step-to-step noise.

One RL step scores only 8 (PPO) or 16 (GRPO) responses, so the per-step ``reward`` jumps around. This
prints the mean of the main columns over consecutive windows of ``--window`` steps, plus the largest
value of each column. Columns that a log does not have (``entropy`` without an entropy bonus,
``reward_std_in_group`` in a PPO log) are left out.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/log_summary.py runs/tutorial/small/ppo/ppo_log.jsonl --window 20
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require

import argparse
import json

COLUMNS = ("reward", "kl", "reward_std_in_group", "eos_rate", "response_len", "clipfrac", "entropy",
           "gen_tokens_per_s", "step_seconds")
SHORT = {"reward_std_in_group": "group_std", "response_len": "len", "eos_rate": "eos",
         "gen_tokens_per_s": "tok/s", "step_seconds": "s/step"}


def read_steps(path: Path) -> list[dict]:
    """The per-step records of a stage log (the first line, the config, is skipped).

    Args:
        path: A ``*_log.jsonl`` file written by the local logger.

    Returns:
        The records that have a ``reward``, in step order.

    Raises:
        SystemExit: If the log has no step records.
    """
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = [r for r in records if "reward" in r]
    if not steps:
        raise SystemExit(f"[log_summary] {path} has no step records yet")
    return steps


def window_rows(steps: list[dict], columns: list[str], window: int) -> list[tuple[str, list[float]]]:
    """Means of ``columns`` over consecutive windows of ``window`` steps.

    Args:
        steps: The per-step records.
        columns: The keys to average.
        window: Steps per window (the last window may be shorter).

    Returns:
        ``(label, means)`` per window, e.g. ``("1-20", [...])``.
    """
    rows = []
    for start in range(0, len(steps), window):
        chunk = steps[start:start + window]
        means = [sum(r[c] for r in chunk) / len(chunk) for c in columns]
        rows.append((f"{chunk[0]['step']}-{chunk[-1]['step']}", means))
    return rows


def main() -> None:
    """Prints the windowed table and the per-column maximum."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", help="e.g. runs/tutorial/small/ppo/ppo_log.jsonl")
    parser.add_argument("--window", type=int, default=20, help="steps per row")
    args = parser.parse_args()
    if args.window < 1:
        raise SystemExit("--window must be at least 1")
    steps = read_steps(require(args.log))
    columns = [c for c in COLUMNS if c in steps[0]]
    print(f"{'steps':>9}" + "".join(f"{SHORT.get(c, c):>11}" for c in columns))
    for label, means in window_rows(steps, columns, args.window):
        print(f"{label:>9}" + "".join(f"{m:>11.3f}" for m in means))
    print(f"{'max':>9}" + "".join(f"{max(r[c] for r in steps):>11.3f}" for c in columns))


if __name__ == "__main__":
    main()
