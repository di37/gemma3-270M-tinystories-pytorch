"""Bytes, a BPE you train yourself, and GPT-2 on the same sentence (tokenizers chapter).

1. ``ByteTokenizer``: one id per UTF-8 byte; ``<|endoftext|>`` gets id 256.
2. ``BPETrainer``: learns byte-level BPE merges from the first ``--train_chars`` characters of the story
   text that ``export_stories.py`` wrote, saves the tokenizer to ``runs/tutorial/tokenizers/`` and loads
   it back; prints its first merges and how it splits the sentence.
3. GPT-2 (tiktoken), the tokenizer the pipeline uses, on the same sentence.

Run from the repository root (a few seconds)::

    .venv/bin/python tutorial/code/data/bpe_demo.py [--vocab_size 8192] [--train_chars 2000000]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, require

import argparse
import json

import tiktoken

from data_processor import BPETokenizer, BPETrainer, ByteTokenizer
from data_processor.tokenizer_compare import read_sample

SENTENCE = "Once upon a time, Lily found a shiny red ball in the park."
RARE = " Tyrannosaurus"
STORIES = RUNS / "tokenizers" / "validation_stories.txt"
SHOWN_MERGES = 12


def show_bytes() -> None:
    """Encodes the sentence, a non-ASCII word and a cut character with the byte tokenizer."""
    tok = ByteTokenizer()
    ids = tok.encode(SENTENCE, add_eot=True)
    print(f"bytes: vocab {tok.vocab_size}, eot id {tok.eot_token}, {len(ids)} ids for {len(SENTENCE)} characters")
    print("  first ids:", ids[:12], "... last:", ids[-3:])
    print("  'café' ->", tok.encode("café"), "| decode of the first 4 bytes:", repr(tok.decode(tok.encode("café")[:4])))


def first_merges(tokenizer: BPETokenizer, count: int) -> list[str]:
    """The first merges BPE learned, in order, with GPT-2's byte-level space shown as ``Ġ``.

    Args:
        tokenizer: A trained BPE tokenizer.
        count: How many merges to return.

    Returns:
        Strings such as ``"Ġ + t"``.
    """
    merges = json.loads(tokenizer.tokenizer.to_str())["model"]["merges"]
    return [" + ".join(m) if isinstance(m, list) else m.replace(" ", " + ") for m in merges[:count]]


def show_bpe(vocab_size: int, train_chars: int) -> None:
    """Trains, saves, reloads and applies a BPE tokenizer.

    Args:
        vocab_size: Requested vocabulary size.
        train_chars: Characters of story text to learn the merges from.
    """
    train, _ = read_sample(require(STORIES), train_chars, 0)
    path = BPETrainer(vocab_size=vocab_size).train(train).save(RUNS / "tokenizers" / f"bpe_{vocab_size}.json")
    tok = BPETokenizer.load(path)
    ids = tok.encode(SENTENCE)
    print(f"bpe: trained on {len(train):,} stories, vocab {tok.vocab_size:,} (asked {vocab_size:,}), "
          f"eot id {tok.eot_token}, saved to {path}")
    print("  first merges:", ", ".join(first_merges(tok, SHOWN_MERGES)))
    print(f"  {len(ids)} ids:", [tok.decode([i]) for i in ids])
    print(f"  {RARE!r} ->", [tok.decode([i]) for i in tok.encode(RARE)])


def show_gpt2() -> None:
    """Encodes the sentence with GPT-2's tokenizer."""
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(SENTENCE)
    print(f"gpt2: vocab {enc.n_vocab:,}, eot id {enc.eot_token}, {len(ids)} ids:", [enc.decode([i]) for i in ids])
    print(f"  {RARE!r} ->", [enc.decode([i]) for i in enc.encode_ordinary(RARE)])


def main() -> None:
    """Shows the three tokenizers on the same sentence."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--train_chars", type=int, default=2_000_000)
    args = parser.parse_args()
    show_bytes()
    show_bpe(args.vocab_size, args.train_chars)
    show_gpt2()


if __name__ == "__main__":
    main()
