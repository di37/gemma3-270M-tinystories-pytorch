"""Command-line arguments of scripts 04-08, defined in one place.

Every stage shares ``--config``, ``--model_config``, ``--device``, ``--limit`` and (except evaluation)
``--max_steps``; ``STAGE_ARGS`` lists the stage-specific paths. ``load_stage`` turns the parsed
arguments into the stage config and the ``Runtime`` and prints the ``[runtime]`` line.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from core.config import MODEL_CONFIG_PATH, load_json_config
from core.precision import precision_from_config
from core.runtime import DEVICE_CHOICES, Runtime

MODELS_DIR = "data/models"
PRETRAINED = f"{MODELS_DIR}/best_model_params.pt"
SFT_MODEL = f"{MODELS_DIR}/sft_model.pt"
REWARD_MODEL = f"{MODELS_DIR}/reward_model.pt"
PPO_POLICY = f"{MODELS_DIR}/ppo_policy.pt"
GRPO_POLICY = f"{MODELS_DIR}/grpo_policy.pt"

ArgSpec = tuple[str, dict[str, Any]]


def _rl_args(out: str) -> list[ArgSpec]:
    """Paths shared by the two RL stages."""
    return [
        ("--sft", {"default": SFT_MODEL, "help": "initial policy and reference model"}),
        ("--reward_model", {"default": REWARD_MODEL}),
        ("--out", {"default": out}),
        ("--train_file", {"default": None, "help": "prompt source (default: the config's train_file)"}),
    ]


# stage -> (config file stem, has --max_steps, stage-specific arguments in --help order)
STAGE_ARGS: dict[str, tuple[str, bool, list[ArgSpec]]] = {
    "sft": ("sft", True, [
        ("--init", {"default": PRETRAINED, "help": "pre-trained weights (02)"}),
        ("--out", {"default": SFT_MODEL}),
        ("--train_file", {"default": None, "help": "default: the config's train_file (downloaded if missing)"}),
        ("--valid_file", {"default": None}),
    ]),
    "reward": ("reward", True, [
        ("--sft", {"default": SFT_MODEL, "help": "initialise the backbone from here"}),
        ("--out", {"default": REWARD_MODEL}),
        ("--train_file", {"default": None}),
        ("--valid_file", {"default": None}),
    ]),
    "ppo": ("ppo", True, _rl_args(PPO_POLICY)),
    "grpo": ("grpo", True, _rl_args(GRPO_POLICY)),
    "eval": ("eval", False, [
        ("--sft", {"default": SFT_MODEL}),
        ("--ppo", {"default": PPO_POLICY}),
        ("--grpo", {"default": GRPO_POLICY}),
        ("--reward_model", {"default": REWARD_MODEL}),
        ("--valid_file", {"default": None}),
        ("--out", {"default": None, "help": "results JSON (default: the config's out)"}),
    ]),
}


def base_parser(stage: str, description: str, with_steps: bool = True) -> argparse.ArgumentParser:
    """The arguments every alignment script shares.

    Args:
        stage: Config file stem: ``config/<stage>_config.json`` is the default ``--config``.
        description: Shown by ``--help``.
        with_steps: Add ``--max_steps`` (evaluation has no training steps to cap).

    Returns:
        A parser to add stage-specific arguments to.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=f"config/{stage}_config.json", help="stage hyper-parameters (JSON)")
    parser.add_argument("--model_config", default=MODEL_CONFIG_PATH,
                        help="model shape; used when a checkpoint does not carry its own")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    if with_steps:
        parser.add_argument("--max_steps", type=int, default=None, help="stop after this many steps (smoke runs)")
    parser.add_argument("--limit", type=int, default=None, help="use at most this many examples/prompts")
    return parser


def build_parser(stage: str, description: str) -> argparse.ArgumentParser:
    """The complete parser of one stage.

    Args:
        stage: A key of ``STAGE_ARGS`` (``"sft"``, ``"reward"``, ``"ppo"``, ``"grpo"``, ``"eval"``).
        description: Shown by ``--help``.

    Returns:
        The parser.

    Raises:
        KeyError: If the stage is unknown.
    """
    config_stem, with_steps, extra = STAGE_ARGS[stage]
    parser = base_parser(config_stem, description, with_steps=with_steps)
    for flag, options in extra:
        parser.add_argument(flag, **options)
    return parser


def parse_stage_args(stage: str, description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line of one stage.

    Args:
        stage: A key of ``STAGE_ARGS``.
        description: Shown by ``--help``.
        argv: Arguments to parse (default: ``sys.argv[1:]``).

    Returns:
        The parsed arguments.
    """
    return build_parser(stage, description).parse_args(argv)


def load_stage(args: argparse.Namespace) -> tuple[dict, Runtime]:
    """Reads the stage config and resolves the device, printing the ``[runtime]`` line.

    Args:
        args: Parsed arguments with ``config`` and ``device``.

    Returns:
        ``(config without its _notes, runtime)``; the runtime follows the config's ``"precision"``
        (``"autocast"`` when the key is absent, e.g. in the evaluation config).

    Raises:
        ValueError: If the config's ``"precision"`` is invalid.
    """
    cfg = load_json_config(args.config)
    runtime = Runtime.resolve(args.device, precision=precision_from_config(cfg))
    print(runtime.describe(), flush=True)
    return cfg, runtime


def capped(value: int, limit: int | None) -> int:
    """Applies ``--limit`` / ``--max_steps``.

    Args:
        value: The configured number.
        limit: The cap from the command line (``None`` = no cap).

    Returns:
        ``value``, or ``limit`` if that is smaller.
    """
    return value if limit is None else min(value, limit)
