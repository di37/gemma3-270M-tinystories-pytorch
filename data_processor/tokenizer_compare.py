"""Comparing tokenizers on the same text: vocabulary size and characters per token.

More characters per token means shorter sequences (cheaper attention, more story per context window)
at the price of a larger embedding table and output head. Run it on TinyStories text::

    python -m data_processor.tokenizer_compare --text_file data/instruct/TinyStories-Instruct-valid.txt \\
        --train_chars 2000000 --eval_chars 500000 --vocab_sizes 1024 4096 8192

It trains byte-level BPE tokenizers on the first ``train_chars`` characters, then measures them, the
byte tokenizer and GPT-2's tiktoken on the next ``eval_chars`` characters (held out from training).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from data_processor.bpe import BPETrainer
from data_processor.byte_tokenizer import ByteTokenizer

STORY_SEPARATOR = "<|endoftext|>"


class Tokenizer(Protocol):
    """What the comparison needs from a tokenizer."""

    @property
    def vocab_size(self) -> int:
        """Number of token ids."""

    def encode(self, text: str) -> list[int]:
        """Encodes one document.

        Args:
            text: Any text.

        Returns:
            Token ids.
        """


@dataclass(frozen=True)
class TokenizerStats:
    """How one tokenizer compresses a text sample.

    Attributes:
        name: Display name.
        vocab_size: Number of token ids.
        n_chars: Characters in the sample.
        n_tokens: Tokens the sample encodes to.
    """

    name: str
    vocab_size: int
    n_chars: int
    n_tokens: int

    @property
    def chars_per_token(self) -> float:
        """Average characters per token (0 for an empty sample)."""
        return self.n_chars / self.n_tokens if self.n_tokens else 0.0


@dataclass(frozen=True)
class _TiktokenAdapter:
    """GPT-2's tiktoken encoding behind the ``Tokenizer`` protocol (special tokens as plain text)."""

    encode_ordinary: Callable[[str], list[int]]
    n_vocab: int

    @property
    def vocab_size(self) -> int:
        """Number of token ids (50,257 for GPT-2)."""
        return self.n_vocab

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text``.

        Args:
            text: Any text.

        Returns:
            GPT-2 token ids.
        """
        return self.encode_ordinary(text)


def gpt2_tokenizer() -> Tokenizer:
    """GPT-2's BPE (the tokenizer of the pre-training pipeline) as a ``Tokenizer``.

    Returns:
        An adapter around ``tiktoken.get_encoding("gpt2")``.
    """
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    return _TiktokenAdapter(encode_ordinary=enc.encode_ordinary, n_vocab=enc.n_vocab)


def tokenizer_stats(name: str, tokenizer: Tokenizer, texts: Iterable[str]) -> TokenizerStats:
    """Counts characters and tokens of ``texts`` under one tokenizer.

    Args:
        name: Display name.
        tokenizer: Anything with ``encode`` and ``vocab_size``.
        texts: The sample, one string per document.

    Returns:
        The counts.
    """
    n_chars = n_tokens = 0
    for text in texts:
        n_chars += len(text)
        n_tokens += len(tokenizer.encode(text))
    return TokenizerStats(name=name, vocab_size=tokenizer.vocab_size, n_chars=n_chars, n_tokens=n_tokens)


def compare_tokenizers(texts: Sequence[str], tokenizers: Mapping[str, Tokenizer]) -> list[TokenizerStats]:
    """Measures every tokenizer on the same texts.

    Args:
        texts: The evaluation sample.
        tokenizers: Display name -> tokenizer.

    Returns:
        One ``TokenizerStats`` per tokenizer, sorted by vocabulary size.
    """
    rows = [tokenizer_stats(name, tok, texts) for name, tok in tokenizers.items()]
    return sorted(rows, key=lambda r: r.vocab_size)


def format_comparison(rows: Sequence[TokenizerStats]) -> str:
    """Formats the comparison as a fixed-width table.

    Args:
        rows: Output of ``compare_tokenizers``.

    Returns:
        A header line and one line per tokenizer (name, vocab size, tokens, chars/token).
    """
    lines = [f"{'tokenizer':<12}{'vocab':>10}{'tokens':>12}{'chars/token':>14}"]
    lines += [f"{r.name:<12}{r.vocab_size:>10,}{r.n_tokens:>12,}{r.chars_per_token:>14.3f}" for r in rows]
    return "\n".join(lines)


def split_documents(text: str) -> list[str]:
    """Splits a TinyStories text file into documents at ``<|endoftext|>``.

    Args:
        text: File contents.

    Returns:
        The non-empty documents, stripped.
    """
    return [d.strip() for d in text.split(STORY_SEPARATOR) if d.strip()]


def read_sample(path: str | os.PathLike, train_chars: int, eval_chars: int) -> tuple[list[str], list[str]]:
    """Reads a training slice and a disjoint evaluation slice from the start of a text file.

    Args:
        path: A TinyStories text file.
        train_chars: Characters for BPE training.
        eval_chars: Characters for the measurement (read right after the training slice).

    Returns:
        ``(train documents, eval documents)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"text file not found: {path}")
    with path.open(encoding="utf-8") as f:
        train, held_out = f.read(train_chars), f.read(eval_chars)
    return split_documents(train), split_documents(held_out)


def main(argv: Sequence[str] | None = None) -> list[TokenizerStats]:
    """Trains BPE tokenizers on a TinyStories slice and prints the comparison table.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Returns:
        The measured rows.
    """
    parser = argparse.ArgumentParser(description="Compare byte, byte-level BPE and GPT-2 tokenizers")
    parser.add_argument("--text_file", default="data/instruct/TinyStories-Instruct-valid.txt")
    parser.add_argument("--train_chars", type=int, default=2_000_000)
    parser.add_argument("--eval_chars", type=int, default=500_000)
    parser.add_argument("--vocab_sizes", type=int, nargs="+", default=[1024, 4096, 8192])
    args = parser.parse_args(argv)
    train, held_out = read_sample(args.text_file, args.train_chars, args.eval_chars)
    tokenizers: dict[str, Tokenizer] = {"bytes": ByteTokenizer()}
    tokenizers.update({f"bpe-{v}": BPETrainer(vocab_size=v).train(train) for v in args.vocab_sizes})
    tokenizers["gpt2"] = gpt2_tokenizer()
    rows = compare_tokenizers(held_out, tokenizers)
    print(f"[data] {len(train)} training documents, {len(held_out)} held-out documents from {args.text_file}")
    print(format_comparison(rows))
    return rows


if __name__ == "__main__":
    main()
