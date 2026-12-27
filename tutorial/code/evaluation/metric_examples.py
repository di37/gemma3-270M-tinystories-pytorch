"""The evaluation's two text metrics on hand-made examples (evaluation chapter).

``word_coverage`` looks for each required word as a whole word, ignoring case, so "hotdog" does not
cover "dog" and "ran" or "jumped" do not cover "run" or "jump". ``distinct_n`` divides the unique
n-grams by all n-grams over all stories together.

Run from the repository root::

    .venv/bin/python tutorial/code/evaluation/metric_examples.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

from alignment.evaluation.metrics import distinct_n, word_coverage

COVERAGE_CASES = (
    ("The Dog ran to the ball. A hotdog was there.", ["dog", "Ball", "run"]),
    ("Tom jumped over the log.", ["jump"]),
    ("Tom likes to jump.", ["jump"]),
)
DISTINCT_CASES = ((["the cat sat on the mat"], 1), (["the cat the cat the cat"], 2),
                  (["the cat sat", "the cat ran"], 2))


def main() -> None:
    """Prints every example with its metric value."""
    for story, words in COVERAGE_CASES:
        print(f"word_coverage({story!r}, {words}) = {word_coverage(story, words):.3f}")
    for stories, n in DISTINCT_CASES:
        print(f"distinct_{n}({stories}) = {distinct_n(stories, n):.3f}")


if __name__ == "__main__":
    main()
