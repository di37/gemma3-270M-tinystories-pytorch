"""A tiny pre-training run, a Ctrl-C in the middle, and a resume (pre-training chapter, Run it).

What a person would do at a terminal, made repeatable:

1. start ``02_pre_training.py`` on the ``tiny`` preset in its own folder (``runs/tutorial/tiny/resume_demo``);
2. send it Ctrl-C (SIGINT) once it has logged micro-batch ``--stop_after`` (default 228, just after the
   evaluation at 200);
3. show what ``training_state.pt`` holds;
4. run the same command again: it prints ``[resume] continuing at micro-batch N`` and finishes;
5. compare its validation losses with an uninterrupted run of the same config on the same device
   (``runs/tutorial/tiny/resume_demo_straight``, run first);
6. run the command a third time: the finished run is not trained again.

It always uses the ``tiny`` preset (400 micro-batches, about half a minute on a GPU), whatever ``SIZE`` is.
The config is ``config/sizes/tiny/training_config.json`` with ``"logger": "local"``, so the log is always
``runs/tutorial/tiny/resume_demo/train_log.jsonl``. Every run of this script starts the demo from scratch.

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/interrupt_and_resume.py [--stop_after 228] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TOKEN_FILES, config_file, stage_dir, write_config_copy, require

import argparse
import json
import shutil
import signal
import subprocess
import time

import torch

from core.runtime import DEVICE_CHOICES

SIZE = "tiny"
DEMO_DIR = stage_dir(SIZE, "resume_demo")
STRAIGHT_DIR = stage_dir(SIZE, "resume_demo_straight")
POLL_SECONDS = 0.05
SHOWN_PREFIXES = ("[logger]", "[resume]", "Traceback", "KeyboardInterrupt")


def logged_steps(log_path: Path) -> set[int]:
    """The micro-batches whose ``batch_loss`` is in the JSONL log so far.

    Args:
        log_path: The run's ``train_log.jsonl`` (it may not exist yet, its last line may be partial).

    Returns:
        The logged micro-batch numbers.
    """
    steps = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "batch_loss" in record:
                steps.add(record["step"])
    return steps


def interrupted_session(command: list[str], log_path: Path, stop_after: int, output: Path) -> int:
    """Starts pre-training and presses Ctrl-C once micro-batch ``stop_after`` has been logged.

    Args:
        command: The pre-training command.
        log_path: Its JSONL log, watched to know when to interrupt.
        stop_after: The micro-batch to wait for.
        output: Where the session's printed output goes.

    Returns:
        The exit code of the interrupted process.
    """
    with output.open("w") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if stop_after in logged_steps(log_path):
                process.send_signal(signal.SIGINT)
                print(f"[demo] sent Ctrl-C after micro-batch {stop_after} was logged")
                break
            time.sleep(POLL_SECONDS)
        return process.wait()


def show_session(output: Path) -> None:
    """Prints the lines of a session that tell the story: logger, resume, last evaluation, interrupt.

    Args:
        output: The session's captured output (progress bars are left out).
    """
    lines = output.read_text(errors="replace").replace("\r", "\n").splitlines()
    evaluations = [line for line in lines if line.startswith("Epoch ")]
    for line in lines:
        if line.startswith(SHOWN_PREFIXES) or (evaluations and line == evaluations[-1]):
            print("   " + line)


def saved_state(path: Path) -> dict:
    """The resumable state a run saved.

    Args:
        path: ``training_state.pt``.

    Returns:
        The loaded dictionary.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def uninterrupted_reference(device_flags: list[str]) -> list[float]:
    """Validation losses of an uninterrupted run of the same config, on the same device.

    GPUs (and different devices) do not give bit-identical numbers, so the reference is always run
    here, from scratch, with the same flags as the interrupted run.

    Args:
        device_flags: ``[]`` or ``["--device", name]``.

    Returns:
        Its ``validation_loss_list``.
    """
    shutil.rmtree(STRAIGHT_DIR, ignore_errors=True)
    config = write_config_copy(config_file(SIZE, "training_config"), STRAIGHT_DIR / "training_config.json",
                               logger="local")
    command = [sys.executable, "02_pre_training.py", "--training_config", str(config),
               "--model_config", config_file(SIZE, "model_config"), "--out_dir", str(STRAIGHT_DIR), *device_flags]
    print("[demo] the uninterrupted reference run first:", " ".join(command[1:]), flush=True)
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    return saved_state(STRAIGHT_DIR / "training_state.pt")["validation_loss_list"]


def compare(straight: list[float], resumed: list[float], eval_every: int) -> None:
    """Prints the validation losses of the resumed run next to the uninterrupted one.

    Args:
        straight: The uninterrupted run's losses.
        resumed: The resumed run's losses.
        eval_every: ``eval_iters`` of the config (the evaluation interval).
    """
    print("micro-batch | uninterrupted val loss | resumed val loss")
    for i, (a, b) in enumerate(zip(straight, resumed, strict=False)):
        print(f"{(i + 1) * eval_every:>11} | {a:>22.4f} | {b:>16.4f}")


def main() -> None:
    """Runs the three sessions and prints what each shows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stop_after", type=int, default=228, help="micro-batch after which to press Ctrl-C")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    args = parser.parse_args()
    for path in TOKEN_FILES:
        require(path)
    device_flags = [] if args.device == "auto" else ["--device", args.device]
    straight = uninterrupted_reference(device_flags)
    shutil.rmtree(DEMO_DIR, ignore_errors=True)
    config = write_config_copy(config_file(SIZE, "training_config"), DEMO_DIR / "training_config.json", logger="local")
    command = [sys.executable, "-u", "02_pre_training.py", "--training_config", str(config),
               "--model_config", config_file(SIZE, "model_config"), "--out_dir", str(DEMO_DIR), *device_flags]
    print("[demo] session 1:", " ".join(command[2:]))
    code = interrupted_session(command, DEMO_DIR / "train_log.jsonl", args.stop_after, DEMO_DIR / "session1.txt")
    show_session(DEMO_DIR / "session1.txt")
    state = saved_state(DEMO_DIR / "training_state.pt")
    print(f"[demo] exit code {code}; training_state.pt: saved epoch {state['epoch']}, best {state['best_val_loss']}, "
          f"scheduler last_epoch {state['scheduler']['last_epoch']}")
    for session in (2, 3):
        output = DEMO_DIR / f"session{session}.txt"
        with output.open("w") as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        print(f"[demo] session {session} (the same command again):")
        show_session(output)
        if session == 2:
            compare(straight, saved_state(DEMO_DIR / "training_state.pt")["validation_loss_list"],
                    json.loads(config.read_text())["eval_iters"])


if __name__ == "__main__":
    main()
