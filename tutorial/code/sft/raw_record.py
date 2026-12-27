"""Prints one record of TinyStories-Instruct exactly as it appears in the file (SFT chapter).

Records are separated by a line that reads ``<|endoftext|>``; inside a record the fields come in varying
order. Record 8,941 (counting from 0, the default) has its Summary after the story and a
``Random sentence:`` line. Compare the output with ``records_and_prompt.py``, which shows it parsed.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/raw_record.py [--index 8941] \\
        [--file data/instruct/TinyStories-Instruct-train.txt]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, require

import argparse

SEPARATOR = "<|endoftext|>"


def raw_record(path: Path, index: int) -> str:
    """The text of record ``index`` (counting every record between separators, from 0).

    Args:
        path: An Instruct text file.
        index: Which record.

    Returns:
        The record's lines, unchanged.

    Raises:
        SystemExit: If the file has fewer records.
    """
    lines, n = [], 0
    with path.open() as f:
        for line in f:
            if line.strip() != SEPARATOR:
                lines.append(line)
                continue
            if n == index:
                return "".join(lines)
            lines, n = [], n + 1
    raise SystemExit(f"{path} has only {n} records")


def main() -> None:
    """Prints the raw record and the separator after it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=int, default=8941)
    parser.add_argument("--file", default=TRAIN_FILE)
    args = parser.parse_args()
    print(raw_record(require(args.file), args.index) + SEPARATOR)


if __name__ == "__main__":
    main()
