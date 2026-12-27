"""Writes a copy of one stage config of a size preset with some values changed, for an experiment.

The RL and evaluation chapters run experiments (an entropy bonus, the KV cache, a lower learning rate, a
group of one) without touching the chain: the copy goes to ``runs/tutorial/<size>/<name>/<stage>_config.json``
and its log (``log_path``) or results file (``out``) is moved into the same folder, so the chain's own
``runs/tutorial/<size>/<stage>/`` files are never overwritten. The path of the copy is the only thing
printed on standard output, so a shell can capture it::

    CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size tiny --stage ppo --name ppo_entropy \\
          --set entropy_coef=0.01)

Each ``--set KEY=VALUE`` is read as JSON (``0.01``, ``true``, ``null``), else kept as a string. A key the
preset's config does not have is refused, so a typo cannot silently do nothing.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/config_variant.py --stage ppo --name ppo_lowlr --set learning_rate=2e-6
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, config_file, size_parser, write_config_copy

import json

STAGES = {"ppo": ("ppo_config", "log_path", "ppo_log.jsonl"),
          "grpo": ("grpo_config", "log_path", "grpo_log.jsonl"),
          "eval": ("eval_config", "out", "eval_results.json")}


def parse_override(text: str) -> tuple[str, object]:
    """Splits one ``KEY=VALUE`` argument and decodes the value.

    Args:
        text: E.g. ``"entropy_coef=0.01"`` or ``"use_kv_cache=true"``.

    Returns:
        ``(key, value)``; the value is JSON-decoded when possible, else the raw string.

    Raises:
        SystemExit: If there is no ``=`` or the key is empty.
    """
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise SystemExit(f"[config_variant] --set needs KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(raw)
    except json.JSONDecodeError:
        return key, raw


def write_variant(size: str, stage: str, name: str, overrides: dict[str, object]) -> Path:
    """Copies the preset's config of ``stage`` into ``runs/tutorial/<size>/<name>/`` with ``overrides``.

    Args:
        size: The size preset.
        stage: ``"ppo"``, ``"grpo"`` or ``"eval"``.
        name: Folder of the experiment under ``runs/tutorial/<size>/``.
        overrides: Keys to change; each must exist in the preset's config.

    Returns:
        The path of the copy.

    Raises:
        SystemExit: If a key is unknown or ``name`` is a folder of the chain itself.
    """
    stem, path_key, file_name = STAGES[stage]
    source = config_file(size, stem)
    known = json.loads(Path(source).read_text())
    unknown = sorted(set(overrides) - set(known))
    if unknown:
        raise SystemExit(f"[config_variant] {source} has no key(s) {unknown}")
    if name in ("pretrain", "sft", "reward_model", "ppo", "grpo", "eval"):
        raise SystemExit(f"[config_variant] --name {name!r} is a chain folder; pick another name")
    folder = RUNS / size / name
    target = folder / f"{stage}_config.json"
    return write_config_copy(source, target, **{path_key: str(folder / file_name), **overrides})


def main() -> None:
    """Writes the copy and prints its path (and only its path) on standard output."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--name", required=True, help="experiment folder under runs/tutorial/<size>/")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    overrides = dict(parse_override(text) for text in args.overrides)
    path = write_variant(args.size, args.stage, args.name, overrides)
    changes = ", ".join(f"{k}={v!r}" for k, v in overrides.items()) or "no changes"
    print(f"[config_variant] {path} ({changes})", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
