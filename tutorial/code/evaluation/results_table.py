"""Reads an ``eval_results.json`` and prints each model's metrics next to the SFT model's (evaluation chapter).

``08_evaluate.py`` prints its table once and saves everything to JSON. This reads that file back, prints
every model's row with the change from the SFT row in brackets, and turns ``word_coverage`` into a count
of required words found (``coverage x words per prompt x prompts``, exact when every prompt lists the same
number of words, as the held-out prompts with ``Words:`` do: three each). A reward-model score that rises
while coverage, end-of-text rate or distinct-2 falls is the pattern to look for.

Run from the repository root::

    .venv/bin/python tutorial/code/evaluation/results_table.py [--size small] [--results PATH]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import require, size_parser, stage_output

import json

from alignment.evaluation.metrics import COLUMNS

WORDS_PER_PROMPT = 3


def format_row(name: str, row: dict, base: dict | None) -> str:
    """One model's metrics, each with its change from the baseline.

    Args:
        name: Model name.
        row: Its metrics.
        base: The SFT row (``None``: print no changes).

    Returns:
        The printed line.
    """
    cells = []
    for c in COLUMNS:
        value = row[c]
        if value is None:
            cells.append(f"{'n/a':>18}")
            continue
        delta = "" if base is None or name == "sft" or base[c] is None else f" ({value - base[c]:+.3f})"
        cells.append(f"{value:>8.3f}{delta:<10}")
    return f"{name:<6}" + "".join(cells)


def main() -> None:
    """Prints the table and the required-word counts."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--results", help="default: runs/tutorial/<size>/eval/eval_results.json")
    args = parser.parse_args()
    path = require(args.results or stage_output(args.size, "eval"))
    results = json.loads(path.read_text())
    models, prompts = results["models"], results["num_prompts"]
    base = models.get("sft")
    print(f"{path}: {prompts} held-out prompts")
    print(f"{'model':<6}" + "".join(f"{c:<18}" for c in COLUMNS))
    for name, row in models.items():
        print(format_row(name, row, base))
    total = WORDS_PER_PROMPT * prompts
    for name, row in models.items():
        if row["word_coverage"] is not None:
            print(f"{name}: about {round(row['word_coverage'] * total)} of {total} required words used")


if __name__ == "__main__":
    main()
