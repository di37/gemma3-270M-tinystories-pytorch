"""Shared by every script in ``tutorial/code/``: the size presets, the chain's files, the device.

Importing this module makes the repository root importable (``from architecture import ...``) and
makes it the working directory, because the project opens ``config/...`` and ``data/...`` with
relative paths. That is why a tutorial script runs the same from any folder::

    .venv/bin/python tutorial/code/generation/toy_logits.py

Every script starts with the same two lines. They append ``tutorial/code/`` to ``sys.path`` (at the end,
so a topic folder such as ``tutorial/code/architecture/`` never shadows a project package), so that
this module can be found::

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from tutorial_lib import ...

The tutorial is one chain. Each stage reads the previous stages' files under ``runs/tutorial/<size>/``::

    pretrain/best_model_params.pt -> sft/sft_model.pt -> reward_model/reward_model.pt
                                  -> ppo/ppo_policy.pt, grpo/grpo_policy.pt -> eval/eval_results.json

``<size>`` is a preset in ``config/sizes/`` (``tiny``, ``small``, ``full``); scripts take ``--size`` and
default to the ``SIZE`` environment variable, else ``small``. ``tutorial/code/chain.py`` holds the
command of every stage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

SIZES = ("tiny", "small", "full")                 # the shipped presets; your own folders work too
DEFAULT_SIZE = "small"
SIZES_DIR = Path("config/sizes")
RUNS = Path("runs/tutorial")                       # everything the tutorial writes (git-ignored)
STAGES = ("pretrain", "sft", "reward_model", "ppo", "grpo", "eval")
STAGE_FILES = {"pretrain": "best_model_params.pt", "sft": "sft_model.pt", "reward_model": "reward_model.pt",
               "ppo": "ppo_policy.pt", "grpo": "grpo_policy.pt", "eval": "eval_results.json"}
STAGE_CONFIGS = {"pretrain": "training_config", "sft": "sft_config", "reward_model": "reward_config",
                 "ppo": "ppo_config", "grpo": "grpo_config", "eval": "eval_config"}
TRAIN_FILE = "data/instruct/TinyStories-Instruct-train.txt"
VALID_FILE = "data/instruct/TinyStories-Instruct-valid.txt"
TOKEN_FILES = ("data/processed_datasets/train.bin", "data/processed_datasets/validation.bin")
REJECTION_MIX = {"other_story": 1.0, "truncated": 1.0, "shuffled": 1.0}   # as in config/reward_config.json


def preset_names() -> list[str]:
    """Every size preset: each folder of ``config/sizes/`` that holds all seven stage configs.

    Returns:
        The folder names, shipped presets first (``tiny``, ``small``, ``full``), then your own, sorted.
    """
    needed = ("model_config", *STAGE_CONFIGS.values())
    found = [d.name for d in SIZES_DIR.iterdir() if d.is_dir() and all((d / f"{n}.json").exists() for n in needed)]
    return [s for s in SIZES if s in found] + sorted(s for s in found if s not in SIZES)


def check_size(size: str) -> str:
    """Checks that a size preset exists; used as the argparse ``type`` of ``--size``.

    Args:
        size: A folder name under ``config/sizes/``, e.g. ``"small"`` or your own ``"medium"``.

    Returns:
        The name, unchanged.

    Raises:
        argparse.ArgumentTypeError: If the folder is missing or lacks one of the seven configs.
    """
    if size not in preset_names():
        raise argparse.ArgumentTypeError(
            f"no size preset {size!r}: config/sizes/{size}/ must hold model_config.json and the six stage "
            f"configs (presets found: {', '.join(preset_names())})")
    return size


def default_size() -> str:
    """The size preset a script uses when ``--size`` is not given.

    Returns:
        ``$SIZE`` if it is set, else ``"small"``.

    Raises:
        SystemExit: If ``$SIZE`` names no preset folder in ``config/sizes/``.
    """
    size = os.environ.get("SIZE", DEFAULT_SIZE)
    try:
        return check_size(size)
    except argparse.ArgumentTypeError as error:
        raise SystemExit(f"[tutorial] SIZE: {error}") from None


def config_file(size: str, name: str) -> str:
    """A config file of a size preset.

    Args:
        size: A preset folder name, e.g. ``"tiny"``, ``"small"``, ``"full"`` or your own.
        name: The file stem, e.g. ``"model_config"`` or ``"sft_config"``.

    Returns:
        The path, e.g. ``config/sizes/small/model_config.json``.
    """
    return f"config/sizes/{size}/{name}.json"


def stage_dir(size: str, stage: str) -> Path:
    """The folder a stage of the chain writes to.

    Args:
        size: The size preset.
        stage: One of ``STAGES``.

    Returns:
        ``runs/tutorial/<size>/<stage>``.
    """
    return RUNS / size / stage


def stage_output(size: str, stage: str) -> str:
    """The file a stage of the chain produces and the next stages read.

    Args:
        size: The size preset.
        stage: One of ``STAGES``.

    Returns:
        E.g. ``runs/tutorial/small/sft/sft_model.pt``.
    """
    return str(stage_dir(size, stage) / STAGE_FILES[stage])


def require(path: str | os.PathLike) -> Path:
    """Stops with a clear message when an input file of a tutorial script does not exist yet.

    Args:
        path: The file the script needs (relative to the repository root).

    Returns:
        The path, when it exists.

    Raises:
        SystemExit: If it does not exist; the message says which command creates it.
    """
    path = Path(path)
    if path.exists():
        return path
    if path.as_posix() in TOKEN_FILES:
        hint = ".venv/bin/python 01_data_preparation.py (the data chapter)"
    elif path.as_posix() in (TRAIN_FILE, VALID_FILE):
        hint = "any of 04-08 downloads it on first use, e.g. the 04_sft.py command of the SFT chapter"
    elif len(path.parts) == 5 and path.parts[:2] == RUNS.parts and path.parts[3] in STAGES:
        hint = f".venv/bin/python tutorial/code/rebuild.py --size {path.parts[2]} --upto {path.parts[3]}"
    else:
        hint = ""
    raise SystemExit(f"[tutorial] {path} does not exist yet." + (f" Create it with: {hint}" if hint else ""))


def pick_device(requested: str = "auto") -> str:
    """The device the project's own rule picks: CUDA, then the Apple GPU (``mps``), then the CPU.

    Args:
        requested: ``"auto"``, ``"cuda"``, ``"mps"`` or ``"cpu"``.

    Returns:
        The device name, e.g. ``"mps"``.
    """
    from core.runtime import Runtime
    return Runtime.resolve(requested).device


def synchronize(device: str) -> None:
    """Waits for queued GPU work, so a timing measures the work and not just its launch.

    Args:
        device: The device the work runs on (``"cuda"``, ``"mps"`` or ``"cpu"``).
    """
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def write_config_copy(source: str | os.PathLike, target: str | os.PathLike, **overrides: object) -> Path:
    """Copies a JSON config with some values changed (its ``_notes`` are dropped).

    Args:
        source: The config to copy.
        target: Where to write the copy; missing folders are created.
        **overrides: Keys to set in the copy.

    Returns:
        The path of the copy.
    """
    values = {k: v for k, v in json.loads(Path(source).read_text()).items() if not k.startswith("_")}
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({**values, **overrides}, indent=2) + "\n")
    return target


def size_parser(description: str, device: bool = True, default: str | None = None) -> argparse.ArgumentParser:
    """An argument parser with the flags most tutorial scripts share: ``--size`` and ``--device``.

    Args:
        description: Shown by ``--help``.
        device: Also add ``--device`` (``auto``, ``cuda``, ``mps`` or ``cpu``; default ``auto``).
        default: A fixed default preset that ignores ``$SIZE``, e.g. ``"full"`` for the scripts that
            show the shipped 270M shape. ``None`` (the usual case) means ``$SIZE``, else ``small``.

    Returns:
        The parser, to add script-specific flags to.

    Raises:
        SystemExit: If ``default`` (or ``$SIZE``) names no preset folder in ``config/sizes/``.
    """
    if default is None:
        size, shown = default_size(), "$SIZE, else small"
    else:
        try:
            size, shown = check_size(default), default
        except argparse.ArgumentTypeError as error:
            raise SystemExit(f"[tutorial] default size: {error}") from None
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--size", type=check_size, default=size,
                        help=f"size preset in config/sizes/ (default: {shown})")
    if device:
        parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    return parser


def meta_model(model_config: dict, **changes: object):
    """Builds a model on PyTorch's ``meta`` device: every tensor has its shape but no memory or values.

    So even the full 270M shape builds instantly, which is all a script needs to count parameters or
    read shapes.

    Args:
        model_config: Model shape, as ``load_model_config`` returns it.
        **changes: Config entries to override, e.g. ``n_kv_groups=4`` or ``vocab_size=8192``.

    Returns:
        The ``Gemma3Model``, with float32 (meta) parameters.
    """
    import torch
    from architecture import Gemma3Model
    with torch.device("meta"):
        return Gemma3Model({**model_config, **changes, "dtype": torch.float32})


def count_parameters(model_config: dict, **changes: object) -> int:
    """Counts a model's parameters without allocating any weights (see ``meta_model``).

    Args:
        model_config: Model shape.
        **changes: Config entries to override before counting.

    Returns:
        The number of parameters.
    """
    return sum(p.numel() for p in meta_model(model_config, **changes).parameters())
