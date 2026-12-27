"""Turns ``validation.bin`` back into plain text, one story per document (tokenizers chapter).

GPT-2's BPE is lossless, so decoding the token file gives back the original TinyStories validation
stories, each followed by ``<|endoftext|>``. That is the format ``python -m data_processor.tokenizer_compare``
reads (``--text_file``), so the tokenizer comparison runs on TinyStories itself with no extra download.

Run from the repository root::

    .venv/bin/python tutorial/code/data/export_stories.py [--out runs/tutorial/tokenizers/validation_stories.txt]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, require

import argparse

import numpy as np
import tiktoken

DEFAULT_OUT = RUNS / "tokenizers" / "validation_stories.txt"
EOT_TEXT = "<|endoftext|>"


def decode_split(path: Path) -> str:
    """Decodes a whole token file to text.

    Args:
        path: A ``.bin`` file of ``uint16`` GPT-2 ids.

    Returns:
        The text; every story ends with ``<|endoftext|>``, which GPT-2's decoder writes out verbatim.
    """
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    return tiktoken.get_encoding("gpt2").decode(ids.tolist())


def main() -> None:
    """Writes the text file and prints its size."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_dir", default="data/processed_datasets")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="text file to write")
    args = parser.parse_args()
    text = decode_split(require(f"{args.data_dir}/validation.bin"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[data] wrote {out}: {text.count(EOT_TEXT):,} stories, {len(text):,} characters")


if __name__ == "__main__":
    main()
