"""A short pre-training run with ``"logger": "tensorboard"``, then what its event files hold.

Pre-training chapter. Copies the preset's ``training_config.json`` with ``"logger": "tensorboard"`` and a
short run (``--max_iters`` micro-batches, an evaluation every ``--eval_iters``) to
``runs/tutorial/<size>/tensorboard_demo/``, runs ``02_pre_training.py`` there from scratch, and reads the
event files back with TensorBoard's own reader: one line per logged tag with its number of points and
last value. The same run also writes the usual ``train_log.jsonl``.

Look at the curves afterwards with ``tensorboard --logdir runs/tutorial/<size>/tensorboard_demo/tensorboard``.

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/tensorboard_demo.py [--size tiny] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TOKEN_FILES, config_file, require, size_parser, stage_dir, write_config_copy

import shutil
import subprocess

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SHOWN_PREFIXES = ("[logger]", "Epoch ")


def run(size: str, max_iters: int, eval_iters: int, device_flags: list[str]) -> Path:
    """Runs the short pre-training with the TensorBoard logger and prints its key lines.

    Args:
        size: The size preset.
        max_iters: Micro-batches to train.
        eval_iters: Evaluation interval (and batches per split).
        device_flags: ``[]`` or ``["--device", name]``.

    Returns:
        The run's folder.
    """
    out = stage_dir(size, "tensorboard_demo")
    shutil.rmtree(out, ignore_errors=True)
    config = write_config_copy(config_file(size, "training_config"), out / "training_config.json",
                               logger="tensorboard", max_iters=max_iters, eval_iters=eval_iters)
    command = [sys.executable, "02_pre_training.py", "--training_config", str(config),
               "--model_config", config_file(size, "model_config"), "--out_dir", str(out), *device_flags]
    print("[demo] " + " ".join(command[1:]), flush=True)
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    for line in (result.stdout + result.stderr).replace("\r", "\n").splitlines():
        if line.startswith(SHOWN_PREFIXES):
            print("   " + line)
    return out


def show_events(event_dir: Path) -> None:
    """Prints every scalar tag in the event files with its point count and last value.

    Args:
        event_dir: The run's TensorBoard directory.
    """
    files = [p for p in event_dir.iterdir() if p.name.startswith("events.out.tfevents")]
    print(f"[demo] {event_dir}: {len(files)} event file(s)")
    events = EventAccumulator(str(event_dir))
    events.Reload()
    for tag in sorted(events.Tags()["scalars"]):
        points = events.Scalars(tag)
        print(f"   {tag:<26} {len(points):>4} points, last at step {points[-1].step}: {points[-1].value:.4f}")


def main() -> None:
    """Runs the demo."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--max_iters", type=int, default=80)
    parser.add_argument("--eval_iters", type=int, default=20)
    args = parser.parse_args()
    for path in TOKEN_FILES:
        require(path)
    flags = [] if args.device == "auto" else ["--device", args.device]
    out = run(args.size, args.max_iters, args.eval_iters, flags)
    show_events(out / "tensorboard" / "train_log")


if __name__ == "__main__":
    main()
