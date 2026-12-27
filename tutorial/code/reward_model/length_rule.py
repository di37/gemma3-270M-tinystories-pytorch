"""How far does "the longer story wins" get on the held-out pairs? (reward-model chapter)

No model is needed for the rule: it builds the held-out pairs exactly as ``05_reward_model.py`` does for
the size preset (the reward config's ``valid_file``, ``num_eval_pairs``, ``rejection_mix``, seed + 1 and
``max_len`` capped by the model's context) and calls the longer sequence (in tokens) the winner, ties
counted as wrong, as in the reward model's evaluation. If the chain's reward model exists, its own
held-out accuracies (stored in the checkpoint) are printed beside the rule, type by type.

Run from the repository root::

    .venv/bin/python tutorial/code/reward_model/length_rule.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, require, size_parser, stage_output

import random
from collections import defaultdict

import torch

from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import build_pairs, encode_pair
from core.config import load_json_config


def length_rule_accuracy(size: str) -> tuple[dict[str, float], dict[str, int]]:
    """Accuracy of "longer wins" on the preset's held-out pairs.

    Args:
        size: The size preset.

    Returns:
        ``(accuracy, count)``: per kind and ``"all"``, the fraction of kept pairs whose chosen side has
        more tokens, and the number of kept pairs.
    """
    cfg = load_json_config(config_file(size, "reward_config"))
    context = load_json_config(config_file(size, "model_config"))["context_length"]
    max_len = min(cfg["max_len"], context)
    records = load_records(require(cfg["valid_file"]), limit=cfg["num_eval_pairs"])
    pairs = build_pairs(records, random.Random(cfg["seed"] + 1), cfg["rejection_mix"])
    enc = get_tokenizer()
    wins, total = defaultdict(int), defaultdict(int)
    for p in pairs:
        encoded = encode_pair(enc, p, max_len=max_len)
        if encoded is None:
            continue
        chosen, rejected = encoded
        for key in (p["kind"], "all"):
            wins[key] += len(chosen) > len(rejected)    # "longer is better", ties count as wrong
            total[key] += 1
    return {k: wins[k] / total[k] for k in sorted(total)}, dict(total)


def main() -> None:
    """Prints the length rule's accuracy per type, next to the trained reward model's when it exists."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    rule, count = length_rule_accuracy(args.size)
    rm_path = Path(stage_output(args.size, "reward_model"))
    trained = torch.load(rm_path, map_location="cpu", weights_only=True)["accuracy"] if rm_path.exists() else {}
    print(f"{'type':12s} {'pairs':>5s} {'longer wins':>11s} {'reward model':>12s}")
    for kind, acc in rule.items():
        model_acc = f"{trained[kind]:.3f}" if kind in trained else "-"
        print(f"{kind:12s} {count[kind]:5d} {acc:11.3f} {model_acc:>12s}")
    if not trained:
        print(f"(no {rm_path} yet: the reward model column fills in after 05_reward_model.py)")


if __name__ == "__main__":
    main()
