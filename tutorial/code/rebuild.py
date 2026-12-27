"""Replays the chain of stages up to one stage, for a reader who skipped (or lost) earlier chapters.

Every chapter builds on the files the earlier chapters wrote under ``runs/tutorial/<size>/``. This script
runs the same scripts with the same flags the chapters show (see ``chain.py``), in order, and skips a
stage that has finished (pass ``--force`` to run it again). Pre-training, PPO and GRPO save before they
finish, so they count as done only when their saved step is the last one: a stopped pre-training run is
resumed, a stopped PPO or GRPO run starts again (``--force`` on pre-training deletes its files first).

Run from the repository root::

    .venv/bin/python tutorial/code/rebuild.py --size small --upto sft     # pre-train, then SFT
    .venv/bin/python tutorial/code/rebuild.py --size tiny --upto eval     # the whole tiny chain (minutes)
    .venv/bin/python tutorial/code/rebuild.py --size tiny --print         # only print the commands
    .venv/bin/python tutorial/code/rebuild.py --size tiny --metrics       # the numbers each stage left (JSON)

``--device cpu`` adds ``--device cpu`` to every command; on the CPU a rerun gives the same numbers.
Needs the token files from the data chapter; 04-08 download TinyStories-Instruct on first use.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from tutorial_lib import (STAGES, TOKEN_FILES, check_size, config_file, default_size, require, stage_dir,
                          stage_output)

import argparse
import json
import shlex
import subprocess
import time

from chain import metrics, stage_args, stages_upto

from core.runtime import DEVICE_CHOICES

PRETRAIN_FILES = ("best_model_params.pt", "training_state.pt", "train_log.jsonl")
# stage -> (config, its target key, file holding the step reached (None = the output), that file's key)
LAST_STEP = {"pretrain": ("training_config", "max_iters", "training_state.pt", "epoch"),
             "ppo": ("ppo_config", "max_steps", None, "step"),
             "grpo": ("grpo_config", "max_steps", None, "step")}


def stage_done(size: str, stage: str) -> bool:
    """Whether a stage of the chain has finished.

    SFT, the reward model and evaluation write their output once, at the end, so they are done when it
    exists. The others write early: pre-training saves ``best_model_params.pt`` at its first evaluation,
    and PPO and GRPO save their policy every ``save_every`` steps. They are done only when the saved
    step is the last one: ``training_state.pt`` at micro-batch ``max_iters - 1`` for pre-training (which
    then resumes a stopped run), the policy file's ``step`` at ``max_steps`` for PPO and GRPO (which
    then start again from the SFT model; they have no resume).

    Args:
        size: The size preset.
        stage: One of ``STAGES``.

    Returns:
        True when the stage can be skipped.
    """
    output = Path(stage_output(size, stage))
    if not output.exists():
        return False
    if stage not in LAST_STEP:
        return True
    import torch
    config_name, key, file, field = LAST_STEP[stage]
    saved = stage_dir(size, stage) / file if file else output
    if not saved.exists():
        return False
    target = json.loads(Path(config_file(size, config_name)).read_text())[key]
    reached = torch.load(saved, map_location="cpu", weights_only=False).get(field, -1)
    return reached >= (target - 1 if stage == "pretrain" else target)


def command(size: str, stage: str, device: str, python: str) -> list[str]:
    """The full command of one stage.

    Args:
        size: The size preset.
        stage: One of ``STAGES``.
        device: ``"auto"`` (no flag, as in the chapters) or a device to force.
        python: The interpreter to run it with.

    Returns:
        The command line.
    """
    args = stage_args(size, stage)
    return [python, *args, *([] if device == "auto" else ["--device", device])]


def run_stage(cmd: list[str]) -> float:
    """Runs one stage, streaming its output.

    Args:
        cmd: The command line.

    Returns:
        Its wall time in seconds.

    Raises:
        SystemExit: If the stage fails.
    """
    start = time.perf_counter()
    if subprocess.run(cmd, check=False).returncode != 0:
        raise SystemExit(f"[rebuild] failed: {shlex.join(cmd)}")
    return time.perf_counter() - start


def build_parser() -> argparse.ArgumentParser:
    """The command line of the script.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=check_size, default=default_size(), help="size preset (default: $SIZE or small)")
    parser.add_argument("--upto", choices=STAGES, default="eval", help="last stage to produce")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--force", action="store_true", help="run stages whose output already exists")
    parser.add_argument("--print", dest="print_only", action="store_true", help="print the commands, run nothing")
    parser.add_argument("--metrics", action="store_true", help="print the numbers the stages left (JSON) and exit")
    return parser


def main() -> None:
    """Runs (or prints) the stages up to ``--upto`` and reports the time of each."""
    args = build_parser().parse_args()
    if args.metrics:
        print(json.dumps(metrics(args.size), indent=1, sort_keys=True))
        return
    stages = stages_upto(args.upto)
    if not args.print_only:
        for path in TOKEN_FILES:
            require(path)
    for stage in stages:
        cmd = command(args.size, stage, args.device, sys.executable)
        shown = shlex.join([".venv/bin/python", *cmd[1:]])
        if args.print_only:
            print(shown)
            continue
        if stage == "pretrain" and args.force:
            for name in PRETRAIN_FILES:
                (stage_dir(args.size, stage) / name).unlink(missing_ok=True)
        elif stage_done(args.size, stage) and not args.force:
            print(f"[rebuild] {stage}: {stage_output(args.size, stage)} exists, skipped (--force runs it again)")
            continue
        print(f"[rebuild] {stage}: {shown}", flush=True)
        print(f"[rebuild] {stage} done in {run_stage(cmd):.1f} s", flush=True)


if __name__ == "__main__":
    main()
