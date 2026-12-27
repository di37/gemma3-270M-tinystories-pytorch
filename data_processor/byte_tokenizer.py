"""``ByteTokenizer``: the simplest possible tokenizer, one token per UTF-8 byte.

Ids 0-255 are the raw bytes, so any text encodes without an unknown token; special tokens (such as
``<|endoftext|>``) get the ids after them, 256, 257, ... It is the baseline the BPE tokenizers are
compared with: no merges, so the sequences are long (about one token per character of English).
"""

from __future__ import annotations

from collections.abc import Sequence

N_BYTES = 256
EOT_TEXT = "<|endoftext|>"


class ByteTokenizer:
    """Encodes text as its UTF-8 bytes plus optional special tokens.

    Attributes:
        special_tokens: The special token strings, in id order (the first has id 256).
    """

    def __init__(self, special_tokens: Sequence[str] = (EOT_TEXT,)) -> None:
        """Assigns ids 256, 257, ... to the special tokens.

        Args:
            special_tokens: Special token strings; must be unique.

        Raises:
            ValueError: If a special token is repeated.
        """
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError(f"duplicate special tokens: {list(special_tokens)}")
        self.special_tokens = tuple(special_tokens)
        self._special_ids = {tok: N_BYTES + i for i, tok in enumerate(self.special_tokens)}

    @property
    def vocab_size(self) -> int:
        """256 byte ids plus one id per special token."""
        return N_BYTES + len(self.special_tokens)

    @property
    def eot_token(self) -> int | None:
        """Id of ``<|endoftext|>``, or ``None`` when it is not one of the special tokens."""
        return self._special_ids.get(EOT_TEXT)

    def special_id(self, token: str) -> int:
        """Id of one special token.

        Args:
            token: The special token string.

        Returns:
            Its id (``>= 256``).

        Raises:
            KeyError: If ``token`` is not a special token of this tokenizer.
        """
        return self._special_ids[token]

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        """Encodes text as bytes; special-token strings inside ``text`` are encoded as plain bytes.

        Args:
            text: Any Unicode text.
            add_eot: Append the ``<|endoftext|>`` id.

        Returns:
            Token ids.

        Raises:
            KeyError: If ``add_eot`` is set but ``<|endoftext|>`` is not a special token.
        """
        ids = list(text.encode("utf-8"))
        return ids + [self.special_id(EOT_TEXT)] if add_eot else ids

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        """Turns ids back into text; invalid UTF-8 (a cut multi-byte character) becomes U+FFFD.

        Args:
            ids: Token ids.
            skip_special: Drop special tokens instead of writing their strings.

        Returns:
            The text.

        Raises:
            ValueError: If an id is outside ``[0, vocab_size)``.
        """
        pieces, buffer = [], bytearray()
        for i in ids:
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} out of range [0, {self.vocab_size})")
            if i < N_BYTES:
                buffer.append(i)
                continue
            pieces.append(buffer.decode("utf-8", errors="replace"))
            buffer = bytearray()
            if not skip_special:
                pieces.append(self.special_tokens[i - N_BYTES])
        pieces.append(buffer.decode("utf-8", errors="replace"))
        return "".join(pieces)
