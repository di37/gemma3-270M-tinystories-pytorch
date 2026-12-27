"""Training a byte-level BPE tokenizer on a text sample with Hugging Face ``tokenizers``.

Byte-level BPE (the GPT-2 scheme) starts from the 256 byte symbols, so it never needs an unknown
token, then repeatedly merges the most frequent adjacent pair into a new symbol until the vocabulary
reaches ``vocab_size``::

    "the the then"  ->  t h e _ t h e _ t h e n  ->  (t,h) -> th  ->  (th,e) -> the  ->  ...

The pre-training pipeline keeps GPT-2's tokenizer (tiktoken); this module exists to compare
vocabularies (see ``tokenizer_compare``). ``tokenizers`` ships with ``transformers`` and is imported
only when a BPE tokenizer is trained or loaded.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EOT_TEXT = "<|endoftext|>"
MIN_VOCAB = 257          # the 256 byte symbols plus at least one special token or merge


def _tokenizers() -> Any:
    """Imports Hugging Face ``tokenizers``, with an actionable error if it is missing."""
    try:
        import tokenizers
    except ImportError as err:   # pragma: no cover - installed with transformers
        raise ImportError("BPE training needs the `tokenizers` package: pip install tokenizers") from err
    return tokenizers


class BPETokenizer:
    """A trained byte-level BPE tokenizer: encode, decode, save and load.

    Attributes:
        tokenizer: The underlying ``tokenizers.Tokenizer``.
    """

    def __init__(self, tokenizer: Any) -> None:
        """Wraps a ``tokenizers.Tokenizer`` (use ``BPETrainer.train`` or ``BPETokenizer.load``).

        Args:
            tokenizer: A byte-level BPE ``tokenizers.Tokenizer``.
        """
        self.tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        """Number of token ids, special tokens included."""
        return self.tokenizer.get_vocab_size(with_added_tokens=True)

    @property
    def eot_token(self) -> int | None:
        """Id of ``<|endoftext|>``, or ``None`` when it was not trained as a special token."""
        return self.token_to_id(EOT_TEXT)

    def token_to_id(self, token: str) -> int | None:
        """Id of a token string.

        Args:
            token: A token as stored in the vocabulary (special tokens verbatim).

        Returns:
            Its id, or ``None`` if the vocabulary does not contain it.
        """
        return self.tokenizer.token_to_id(token)

    def encode(self, text: str) -> list[int]:
        """Encodes text (special-token strings in it are matched as special tokens).

        Args:
            text: Any Unicode text.

        Returns:
            Token ids.
        """
        return self.tokenizer.encode(text).ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decodes ids back to text (special tokens are dropped).

        Args:
            ids: Token ids.

        Returns:
            The text.
        """
        return self.tokenizer.decode(list(ids))

    def save(self, path: str | os.PathLike) -> Path:
        """Writes the tokenizer as one JSON file (parent directories are created).

        Args:
            path: Destination, e.g. ``data/tokenizers/bpe_4096.json``.

        Returns:
            The written path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> BPETokenizer:
        """Reads a tokenizer written by ``save``.

        Args:
            path: The JSON file.

        Returns:
            The tokenizer.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
        """
        if not Path(path).exists():
            raise FileNotFoundError(f"tokenizer file not found: {path}")
        return cls(_tokenizers().Tokenizer.from_file(str(path)))


@dataclass(frozen=True)
class BPETrainer:
    """Settings of a byte-level BPE training run.

    Attributes:
        vocab_size: Final vocabulary size (256 byte symbols + merges + special tokens).
        min_frequency: A pair must occur at least this often to be merged.
        special_tokens: Special tokens added to the vocabulary (never split, never merged).
    """

    vocab_size: int
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = (EOT_TEXT,)

    def __post_init__(self) -> None:
        """Validates the settings.

        Raises:
            ValueError: If ``vocab_size`` is below 257 or ``min_frequency`` below 1.
        """
        if self.vocab_size < MIN_VOCAB:
            raise ValueError(f"vocab_size must be at least {MIN_VOCAB} (256 bytes + 1), got {self.vocab_size}")
        if self.min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {self.min_frequency}")

    def train(self, texts: Iterable[str]) -> BPETokenizer:
        """Learns the merges from ``texts``.

        Args:
            texts: The training sample (e.g. a few thousand TinyStories).

        Returns:
            The trained tokenizer.

        Raises:
            ValueError: If ``texts`` is empty.
        """
        texts = list(texts)
        if not texts:
            raise ValueError("cannot train a BPE tokenizer on an empty sample")
        tk = _tokenizers()
        tokenizer = tk.Tokenizer(tk.models.BPE())
        tokenizer.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = tk.decoders.ByteLevel()
        trainer = tk.trainers.BpeTrainer(vocab_size=self.vocab_size, min_frequency=self.min_frequency,
                                         special_tokens=list(self.special_tokens), show_progress=False,
                                         initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet())
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return BPETokenizer(tokenizer)
