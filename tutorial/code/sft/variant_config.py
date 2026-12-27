"""Writes a copy of a stage config with some values changed, for experiments beside the chain (SFT, reward model).

The copy is ``runs/tutorial/<size>/<stage>_variants/<name>/<config>.json``. Its ``log_path`` points into
the same folder, so an experiment never overwrites the chain's own log, and the folder is the natural
place for the experiment's checkpoint (``--out``). Values are read as JSON when they parse (``16``,
``1.5``, ``null``, ``true``) and as plain strings otherwise (``length``, ``margin``). Only keys the
preset's config already has can be set, so a typo stops with a message instead of being ignored.

Run from the repository root; it prints the path of the copy::

    .venv/bin/python tutorial/code/sft/variant_config.py --stage sft --name length \\
        --set curriculum=length --set eval_generate_n=16
    .venv/bin/python tutorial/code/sft/variant_config.py --stage reward_model --name margin --set loss=margin
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import STAGE_CONFIGS, config_file, require, size_parser, stage_dir, write_config_copy

import json
import re

VARIANT_STAGES = ("sft", "reward_model", "ppo", "grpo", "eval")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_setting(text: str) -> tuple[str, object]:
    """Splits one ``--set`` argument into a key and a value.

    Args:
        text: ``"key=value"``; the value is parsed as JSON when possible, else kept as a string.

    Returns:
        ``(key, value)``.

    Raises:
        SystemExit: If there is no ``=`` or the key is empty.
    """
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise SystemExit(f"[variant] --set needs key=value, got {text!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key, value


def variant_config(size: str, stage: str, name: str, settings: list[str]) -> Path:
    """Writes the config copy of one experiment.

    Args:
        size: The size preset whose config is copied.
        stage: The chain stage (``"sft"``, ``"reward_model"``, ...).
        name: The experiment's folder name (letters, digits, ``_``, ``.``, ``-``).
        settings: ``"key=value"`` strings to change in the copy.

    Returns:
        The path of the copy.

    Raises:
        SystemExit: If the name is not a plain folder name or a key is not in the preset's config.
    """
    if not NAME_PATTERN.match(name):
        raise SystemExit(f"[variant] --name must be a plain folder name, got {name!r}")
    stem = STAGE_CONFIGS[stage]
    source = require(config_file(size, stem))
    known = json.loads(source.read_text())
    overrides = dict(parse_setting(s) for s in settings)
    unknown = sorted(k for k in overrides if k not in known)
    if unknown:
        raise SystemExit(f"[variant] {source} has no key {', '.join(unknown)}")
    folder = stage_dir(size, stage).with_name(f"{stage}_variants") / name
    overrides["log_path"] = str(folder / Path(known["log_path"]).name)
    return write_config_copy(source, folder / f"{stem}.json", **overrides)


def main() -> None:
    """Writes the copy, then prints its path and the values that differ from the preset."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--stage", choices=VARIANT_STAGES, required=True)
    parser.add_argument("--name", required=True, help="folder name of the experiment")
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    path = variant_config(args.size, args.stage, args.name, args.settings)
    changed = dict(parse_setting(s) for s in args.settings)
    print(f"[variant] wrote {path} with {json.dumps(changed)}; log in {path.parent}")


if __name__ == "__main__":
    main()
