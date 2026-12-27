"""Pairs the reward-model stage keeps per damage type, and how often the chosen side is longer (reward-model chapter).

The same steps as ``05_reward_model.py`` with the size preset's reward config: ``num_train_pairs``
records from ``train_skip`` (seed ``seed``) and ``num_eval_pairs`` valid records (seed ``seed + 1``),
with ``max_len`` capped by the model's context. For each slice and type: the kept pairs and how many of
them have a chosen sequence with more tokens than the rejected one (what a reward model that only counts
tokens would get right), and how many have two sides of the same length (a tie for such a model).

Run from the repository root (about half a minute for the small preset)::

    .venv/bin/python tutorial/code/reward_model/pair_counts.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, require, size_parser

import random
from collections import Counter

from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import KINDS, build_pairs, encode_pair
from core.config import load_json_config


def slice_counts(path: str, limit: int, skip: int, seed: int, mix: dict,
                 max_len: int) -> tuple[int, Counter, Counter, Counter]:
    """Builds and encodes one slice of pairs and counts them.

    Args:
        path: The Instruct file.
        limit: Records to read.
        skip: Records to skip first.
        seed: Seed of the pair builder.
        mix: The rejection mix.
        max_len: Longest allowed sequence.

    Returns:
        ``(pairs built, kept per kind, kept pairs whose chosen side has more tokens per kind, kept pairs
        whose two sides have the same number of tokens per kind)``.
    """
    enc = get_tokenizer()
    pairs = build_pairs(load_records(require(path), limit=limit, skip=skip), random.Random(seed), mix)
    kept, longer, ties = Counter(), Counter(), Counter()
    for pair in pairs:
        encoded = encode_pair(enc, pair, max_len)
        if encoded is None:
            continue
        kept[pair["kind"]] += 1
        longer[pair["kind"]] += len(encoded[0]) > len(encoded[1])
        ties[pair["kind"]] += len(encoded[0]) == len(encoded[1])
    return len(pairs), kept, longer, ties


def main() -> None:
    """Prints, for the train and held-out slices, the kept pairs and the chosen-is-longer counts."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    cfg = load_json_config(config_file(args.size, "reward_config"))
    max_len = min(cfg["max_len"], load_json_config(config_file(args.size, "model_config"))["context_length"])
    slices = (("train", cfg["train_file"], cfg["num_train_pairs"], cfg["train_skip"], cfg["seed"]),
              ("held-out", cfg["valid_file"], cfg["num_eval_pairs"], 0, cfg["seed"] + 1))
    for name, path, limit, skip, seed in slices:
        built, kept, longer, ties = slice_counts(path, limit, skip, seed, cfg["rejection_mix"], max_len)
        print(f"{name}: {built} pairs built, {sum(kept.values())} kept (max_len {max_len})")
        for kind in KINDS:
            print(f"   {kind:12s} kept {kept[kind]:5d} | chosen has more tokens in {longer[kind]:5d} "
                  f"| same number in {ties[kind]:5d}")
        print(f"   all          kept {sum(kept.values()):5d} | chosen has more tokens in {sum(longer.values()):5d} "
              f"| same number in {sum(ties.values()):5d}")


if __name__ == "__main__":
    main()
