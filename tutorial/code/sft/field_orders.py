"""Counts the field orders in the first 20,000 raw records of the Instruct train file (SFT chapter).

Shows why ``parse_record`` treats every header as a field boundary: the fields come in many orders, and
in many records the Summary follows the story. Also counts ``Random sentence:`` lines and records with
no ``Story:`` line.

Run from the repository root (a few seconds)::

    .venv/bin/python tutorial/code/sft/field_orders.py [--records 20000] [--top 15]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, require

import argparse
import collections
import re
from collections.abc import Iterator

HEADER = re.compile(r"^(Features|Words|Summary|Random sentence|Story):")


def raw_records(path: Path, limit: int) -> Iterator[str]:
    """The first ``limit`` raw records of an Instruct file.

    Args:
        path: The file.
        limit: How many records.

    Yields:
        Each record's text.
    """
    lines, n = [], 0
    with path.open() as f:
        for line in f:
            if line.strip() == "<|endoftext|>":
                yield "".join(lines)
                lines, n = [], n + 1
                if n >= limit:
                    return
            else:
                lines.append(line)


def main() -> None:
    """Prints the most common field orders with the first record that has each, then the counts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    orders, first, random_sentence, no_story = collections.Counter(), {}, 0, 0
    for n, text in enumerate(raw_records(require(TRAIN_FILE), args.records)):
        order = tuple(m.group(1) for m in map(HEADER.match, text.split("\n")) if m)
        orders[order] += 1
        first.setdefault(order, n)
        random_sentence += "Random sentence" in order
        no_story += "Story" not in order
    print(f"{len(orders)} different field orders in {sum(orders.values())} records")
    for order, count in orders.most_common(args.top):
        print(f"{count:6d}  {' -> '.join(order)}  (first at record {first[order]})")
    print(f"records with a Random sentence line: {random_sentence}; without a Story line: {no_story}")


if __name__ == "__main__":
    main()
