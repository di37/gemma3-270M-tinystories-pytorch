"""Prompts, seeded sampling and decoding for ``sample.py`` (and the prompt of ``visualize_attention.py``).

Sampling reuses the alignment sampler (``alignment.rl.sampling.generate``): the prompt is repeated
``num_samples`` times in one batch, every row stops at ``<|endoftext|>``, and the logits are sampled in
float32.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass

import tiktoken
import torch.nn as nn

from alignment.data.instruct import EOS_ID, format_prompt
from alignment.rl.sampling import generate

DEFAULT_PROMPT = "Once upon a time"


def _split_list(value: str | None) -> list[str]:
    """``"dog, ball"`` -> ``["dog", "ball"]``; ``None`` -> ``[]``."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def instruction_prompt(instruction: str | None, words: str | None = None, features: str | None = None) -> str:
    """Wraps an instruction in the SFT prompt template (``alignment.data.instruct.format_prompt``).

    The template has no free-text instruction field, so the instruction becomes the story ``Summary``.

    Args:
        instruction: One sentence describing the story, or ``None``.
        words: Comma-separated words the story must use, or ``None``.
        features: Comma-separated features (e.g. ``"Dialogue, BadEnding"``), or ``None``.

    Returns:
        ``"Write a story.\\nWords: ...\\nFeatures: ...\\nSummary: ...\\nStory:"`` with only the given fields.
    """
    record = {"words": _split_list(words), "features": _split_list(features), "summary": instruction or None}
    return format_prompt(record)


def encode_text(enc: tiktoken.Encoding, text: str) -> list[int]:
    """Token ids of a prompt; an empty prompt starts right after an ``<|endoftext|>``, like a new story.

    Args:
        enc: The GPT-2 tokenizer.
        text: The prompt text.

    Returns:
        At least one token id.
    """
    return enc.encode_ordinary(text) if text else [EOS_ID]


@dataclass(frozen=True)
class Completion:
    """One sampled continuation.

    Attributes:
        ids: The new token ids, without the final ``<|endoftext|>``.
        ended: Whether the model produced ``<|endoftext|>`` (otherwise it hit ``max_new_tokens``).
    """

    ids: tuple[int, ...]
    ended: bool

    @classmethod
    def from_ids(cls, ids: list[int], eos_id: int = EOS_ID) -> Completion:
        """Splits the sampler's output into text ids and the end-of-text flag.

        Args:
            ids: New token ids as ``generate`` returns them (ending with ``eos_id`` if the row stopped).
            eos_id: The end-of-text id.

        Returns:
            The completion.
        """
        ended = bool(ids) and ids[-1] == eos_id
        return cls(ids=tuple(ids[:-1] if ended else ids), ended=ended)

    def text(self, enc: tiktoken.Encoding) -> str:
        """Decodes the continuation.

        Args:
            enc: The GPT-2 tokenizer.

        Returns:
            The generated text.
        """
        return enc.decode(list(self.ids))


def sample_completions(model: nn.Module, prompt_ids: list[int], num_samples: int, max_new_tokens: int,
                       temperature: float = 1.0, top_k: int | None = None,
                       ctx: AbstractContextManager | None = None, top_p: float | None = None) -> list[Completion]:
    """Samples ``num_samples`` continuations of one prompt in a single batch.

    Seed the random number generator first (``core.runtime.seed_everything``) for repeatable text.

    Args:
        model: A ``Gemma3Model`` in eval mode.
        prompt_ids: The prompt's token ids.
        num_samples: Number of continuations.
        max_new_tokens: Upper bound on each continuation's length.
        temperature: Softmax temperature; ``0`` is greedy.
        top_k: Sample only among the ``top_k`` most likely tokens (``None`` = all).
        ctx: Context for the forward passes (``Runtime.autocast()``), ``None`` = none.
        top_p: Sample only from the smallest set of tokens whose probabilities sum to ``top_p``
            (nucleus sampling; ``None`` = no filter).

    Returns:
        One ``Completion`` per sample.

    Raises:
        ValueError: If the prompt plus ``max_new_tokens`` does not fit in the model's context.
    """
    rows = generate(model, [list(prompt_ids)] * num_samples, max_new_tokens, temperature=temperature,
                    top_k=top_k, eos_id=EOS_ID, ctx=ctx, top_p=top_p)
    return [Completion.from_ids(row) for row in rows]
