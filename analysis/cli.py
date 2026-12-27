"""Command-line arguments shared by ``sample.py``, ``evaluate_checkpoint.py`` and ``visualize_attention.py``.

Every tool takes ``--checkpoint`` (any file the pipeline writes), ``--model_config`` (only read for
files without their own config), ``--device`` and ``--seed``; the sampling and attention tools also
share the prompt arguments.
"""

from __future__ import annotations

import argparse

from alignment.cli import PRETRAINED
from analysis.checkpoints import LoadedCheckpoint, load_checkpoint
from analysis.generation import DEFAULT_PROMPT, instruction_prompt
from core.config import MODEL_CONFIG_PATH
from core.runtime import DEVICE_CHOICES, Runtime, seed_everything

DEFAULT_SEED = 2024


def checkpoint_parser(description: str, default_checkpoint: str = PRETRAINED) -> argparse.ArgumentParser:
    """A parser with the arguments every tool shares.

    Args:
        description: Shown by ``--help``.
        default_checkpoint: Default of ``--checkpoint``.

    Returns:
        A parser to add tool-specific arguments to.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", default=default_checkpoint,
                        help="best_model_params.pt, sft_model.pt, ppo_policy.pt, grpo_policy.pt, reward_model.pt "
                             "or training_state.pt (the format is detected)")
    parser.add_argument("--model_config", default=MODEL_CONFIG_PATH,
                        help="model shape; only read for files without their own (best_model_params.pt)")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (same seed, same output)")
    return parser


def add_prompt_args(parser: argparse.ArgumentParser) -> None:
    """Adds ``--prompt`` or the instruction template's ``--instruction`` / ``--words`` / ``--features``.

    Args:
        parser: The parser to extend.
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", default=None,
                       help=f"raw text to continue (default {DEFAULT_PROMPT!r}; '' starts a new story)")
    group.add_argument("--instruction", default=None,
                       help="one-sentence story summary, wrapped in the SFT prompt template")
    parser.add_argument("--words", default=None, help="instruction template: comma-separated required words")
    parser.add_argument("--features", default=None, help="instruction template: e.g. 'Dialogue, BadEnding'")


def prompt_from_args(args: argparse.Namespace) -> str:
    """The prompt text the arguments ask for.

    Args:
        args: Parsed arguments with ``prompt``, ``instruction``, ``words`` and ``features``.

    Returns:
        The raw ``--prompt``, the SFT template filled from the instruction arguments, or ``DEFAULT_PROMPT``.

    Raises:
        SystemExit: If ``--words`` / ``--features`` are combined with ``--prompt``.
    """
    template_args = (args.instruction, args.words, args.features)
    if args.prompt is not None and any(template_args):
        raise SystemExit("--words and --features fill the instruction template; use them without --prompt")
    if any(template_args):
        return instruction_prompt(*template_args)
    return DEFAULT_PROMPT if args.prompt is None else args.prompt


def open_checkpoint(args: argparse.Namespace) -> tuple[LoadedCheckpoint, Runtime]:
    """Resolves the device, loads the checkpoint onto it and seeds every generator.

    Prints the ``[runtime]`` and ``[checkpoint]`` lines.

    Args:
        args: Parsed arguments from ``checkpoint_parser``.

    Returns:
        ``(loaded checkpoint with the model on the device, runtime)``.

    Raises:
        SystemExit: If the device is unavailable or the checkpoint is missing or unknown.
    """
    runtime = Runtime.resolve(args.device)
    print(runtime.describe(), flush=True)
    loaded = load_checkpoint(args.checkpoint, args.model_config)
    print(loaded.describe(), flush=True)
    loaded.model.to(runtime.device)
    seed_everything(args.seed)
    return loaded, runtime


def require_positive(**values: float | None) -> None:
    """Fails fast on numeric arguments that must be at least 1 (``None`` = not given, allowed).

    Args:
        **values: Argument name -> value.

    Raises:
        SystemExit: Naming the first argument below 1.
    """
    for name, value in values.items():
        if value is not None and value < 1:
            raise SystemExit(f"--{name} must be at least 1, got {value}")
