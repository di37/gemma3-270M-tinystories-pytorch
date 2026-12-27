"""Makes your own size preset: a copy of an existing one with the values you choose (pre-training chapter).

A preset is just a folder of seven JSON files in ``config/sizes/``. This script copies one
(``--from``) to ``config/sizes/<name>/``, points every output path inside it (``runs/tutorial/<from>/...``)
at ``runs/tutorial/<name>/...``, applies your changes to the model and training configs, and checks the
result: the training config must load, the model must build, and ``layer_types`` must have one entry
per layer. When you change ``n_layers`` without giving ``layer_types``, the Gemma 3 pattern is rebuilt:
five sliding-window layers, then one global layer, and the last layer is always global.

Values are JSON (``emb_dim=96``, ``learning_rate=3e-4``, ``qk_norm=true``). Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/new_preset.py --from tiny --name mine \\
        --model emb_dim=96 hidden_dim=192 --training max_iters=200
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import argparse
import json
import re
import shutil

import torch

from architecture import Gemma3Model, load_model_config
from core.config import TrainingConfig

SIZES_DIR = Path("config/sizes")
GLOBAL_EVERY = 6                     # Gemma 3: five sliding-window layers, then one global layer
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_overrides(pairs: list[str]) -> dict:
    """Turns ``key=value`` arguments into a dict, reading each value as JSON.

    Args:
        pairs: E.g. ``["emb_dim=96", "qk_norm=true"]``.

    Returns:
        E.g. ``{"emb_dim": 96, "qk_norm": True}``.

    Raises:
        SystemExit: If an argument has no ``=`` or its value is not JSON.
    """
    values = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"[preset] expected key=value, got {pair!r}")
        try:
            values[key] = json.loads(raw)
        except json.JSONDecodeError as err:
            raise SystemExit(f"[preset] {key}: {raw!r} is not a JSON value (strings need quotes)") from err
    return values


def gemma_layer_types(n_layers: int) -> list[str]:
    """The Gemma 3 attention pattern for ``n_layers`` layers.

    Args:
        n_layers: Number of transformer blocks.

    Returns:
        ``"sliding_attention"`` / ``"full_attention"`` per layer; every sixth and the last are global.
    """
    return ["full_attention" if (i + 1) % GLOBAL_EVERY == 0 or i == n_layers - 1 else "sliding_attention"
            for i in range(n_layers)]


def update_json(path: Path, overrides: dict) -> dict:
    """Applies overrides to one JSON file of the new preset, keeping its ``_notes``.

    Args:
        path: The file.
        overrides: Keys to set; every one must already exist in the file.

    Returns:
        The new contents.

    Raises:
        SystemExit: If a key is not in the file (most likely a typo).
    """
    values = json.loads(path.read_text())
    unknown = sorted(set(overrides) - set(values))
    if unknown:
        raise SystemExit(f"[preset] {path.name} has no key(s) {unknown}")
    if "n_layers" in overrides and "layer_types" not in overrides:
        overrides = {**overrides, "layer_types": gemma_layer_types(overrides["n_layers"])}
    updated = {**values, **overrides}
    path.write_text(json.dumps(updated, indent=2) + "\n")
    return updated


def copy_preset(source: Path, target: Path, old: str, new: str) -> None:
    """Copies the preset folder and rewrites its output paths.

    Args:
        source: ``config/sizes/<from>``.
        target: ``config/sizes/<name>`` (must not exist).
        old: The source preset's name.
        new: The new preset's name.
    """
    shutil.copytree(source, target)
    for path in sorted(target.glob("*.json")):
        path.write_text(path.read_text().replace(f"runs/tutorial/{old}/", f"runs/tutorial/{new}/"))


def check(target: Path) -> int:
    """Loads both configs and builds the model, as ``02_pre_training.py`` would.

    Args:
        target: The new preset folder.

    Returns:
        The model's parameter count.

    Raises:
        SystemExit: If ``layer_types`` does not match ``n_layers``.
    """
    TrainingConfig.from_json(target / "training_config.json")
    model_config = load_model_config(target / "model_config.json")
    if len(model_config["layer_types"]) != model_config["n_layers"]:
        raise SystemExit(f"[preset] layer_types has {len(model_config['layer_types'])} entries for "
                         f"{model_config['n_layers']} layers")
    with torch.device("meta"):
        model = Gemma3Model({**model_config, "dtype": torch.float32})
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    """Creates, edits and checks the new preset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", default="small", help="preset to copy (default small)")
    parser.add_argument("--name", required=True, help="name of the new preset (letters, digits, - and _)")
    parser.add_argument("--model", nargs="*", default=[], help="model_config.json changes, key=value")
    parser.add_argument("--training", nargs="*", default=[], help="training_config.json changes, key=value")
    args = parser.parse_args()
    source, target = SIZES_DIR / args.source, SIZES_DIR / args.name
    if not NAME_PATTERN.match(args.name):
        raise SystemExit(f"[preset] invalid name {args.name!r}")
    if not source.is_dir():
        raise SystemExit(f"[preset] {source} does not exist")
    if target.exists():
        raise SystemExit(f"[preset] {target} already exists; edit it, or delete it first")
    copy_preset(source, target, args.source, args.name)
    try:
        model = update_json(target / "model_config.json", parse_overrides(args.model))
        training = update_json(target / "training_config.json", parse_overrides(args.training))
        params = check(target)
    except BaseException:
        shutil.rmtree(target)              # never leave a half-made preset behind
        raise
    print(f"[preset] wrote {target}/ (outputs go to runs/tutorial/{args.name}/)")
    print(f"[preset] model: {model['n_layers']} layers, emb {model['emb_dim']}, {params / 1e6:.2f}M parameters; "
          f"training: {training['max_iters']} micro-batches of {training['batch_size']} x {training['block_size']}")


if __name__ == "__main__":
    main()
