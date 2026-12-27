"""Preference pairs as the reward-model stage builds them: one of each damage type (reward-model chapter).

The first 400 records of the reward model's slice (train records from 20,000 on), seed 1234 and the
shipped rejection mix, as ``05_reward_model.py --limit 400`` builds them. Prints how many pairs of each
kind there are, then for pairs 54 (other_story), 296 (truncated) and 278 (shuffled) the prompt, both
stories and their token view (``--full`` prints the stories in full).

Run from the repository root::

    .venv/bin/python tutorial/code/reward_model/pair_examples.py [--full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import REJECTION_MIX, TRAIN_FILE, require

import argparse
import random
from collections import Counter

from alignment.data.instruct import format_prompt, get_tokenizer, load_records
from alignment.data.preferences import build_pairs, encode_pair

SHOWN = (54, 296, 278)


def shorten(text: str, full: bool) -> str:
    """The text, or its start and end when it is long.

    Args:
        text: A story.
        full: Return it unchanged.

    Returns:
        The text to print.
    """
    return text if full or len(text) < 240 else f"{text[:120]} ... {text[-100:]}"


def main() -> None:
    """Prints the kind counts and the three example pairs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="print whole stories")
    args = parser.parse_args()
    records = load_records(require(TRAIN_FILE), limit=400, skip=20000)
    pairs = build_pairs(records, random.Random(1234), REJECTION_MIX)
    print(Counter(p["kind"] for p in pairs))
    enc = get_tokenizer()
    for i in SHOWN:
        pair = pairs[i]
        chosen, rejected = encode_pair(enc, pair, max_len=384)
        print(f"\n===== pair {i}: {pair['kind']} =====\n{format_prompt(pair['record'])}")
        print("CHOSEN:  ", shorten(pair["chosen"], args.full))
        print("REJECTED:", shorten(pair["rejected"], args.full))
        print(f"tokens {len(chosen)} vs {len(rejected)} | last ids {chosen[-2:]} {rejected[-2:]}")


if __name__ == "__main__":
    main()
