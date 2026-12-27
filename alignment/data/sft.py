"""Supervised fine-tuning data: prompt + response sequences whose loss counts only the response.

::

    input_ids:  [Write a story. ... Story:][ Once upon a time ... The end.][EOS][PAD PAD]
    labels:     [-100  -100  ...     -100][ Once upon a time ... The end.][EOS][-100 -100]

-100 is ``F.cross_entropy``'s default ignore_index. The prompt is context, not something to imitate,
and padding shares the id 50256 with the real end-of-text, so masking goes by *position*, never by id.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from typing import TypeVar

import tiktoken
import torch
import torch.nn.functional as F

from alignment.data.instruct import PAD_ID, encode_prompt, encode_response

IGNORE_INDEX = -100
CURRICULA = (None, "none", "length")   # "curriculum" values of the SFT config

Example = tuple[list[int], list[int]]
T = TypeVar("T")


def build_sft_example(prompt_ids: Sequence[int], response_ids: Sequence[int], max_len: int) -> Example | None:
    """Builds ``(input_ids, labels)`` for one prompt/response pair.

    Over-long examples are dropped rather than cut, so every trained response keeps its end-of-text.

    Args:
        prompt_ids: Prompt token ids.
        response_ids: Response token ids (ending with end-of-text).
        max_len: Longest allowed sequence.

    Returns:
        Two lists of equal length, or ``None`` when the example does not fit in ``max_len``.
    """
    if len(prompt_ids) + len(response_ids) > max_len:
        return None
    input_ids = list(prompt_ids) + list(response_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)
    return input_ids, labels


def split_example(example: Example) -> tuple[list[int], list[int]]:
    """Recovers the prompt and the gold response from an SFT example (the inverse of ``build_sft_example``).

    Args:
        example: ``(input_ids, labels)`` without padding.

    Returns:
        ``(prompt_ids, response_ids)``; the response ends with end-of-text.
    """
    input_ids, labels = example
    n_prompt = sum(1 for label in labels if label == IGNORE_INDEX)
    return list(input_ids[:n_prompt]), list(input_ids[n_prompt:])


def encode_examples(enc: tiktoken.Encoding, records: list[dict], max_len: int) -> tuple[list[Example], int]:
    """Turns Instruct records into SFT examples.

    Args:
        enc: The GPT-2 tokenizer.
        records: Parsed Instruct records.
        max_len: Longest allowed sequence.

    Returns:
        ``(examples, number_dropped_for_length)``.
    """
    examples = [build_sft_example(encode_prompt(enc, r), encode_response(enc, r["story"]), max_len) for r in records]
    kept = [e for e in examples if e is not None]
    return kept, len(examples) - len(kept)


def collate_sft(examples: list[Example]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pads a list of examples to the longest one.

    Args:
        examples: ``(input_ids, labels)`` pairs.

    Returns:
        ``(input_ids, labels)``, two ``(B, T)`` LongTensors; inputs padded with ``PAD_ID``, labels
        with ``IGNORE_INDEX``.
    """
    width = max(len(ids) for ids, _ in examples)
    ids = [x + [PAD_ID] * (width - len(x)) for x, _ in examples]
    labels = [y + [IGNORE_INDEX] * (width - len(y)) for _, y in examples]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def iterate_batches(examples: Sequence[T], batch_size: int, seed: int, epochs: int = 1) -> Iterator[list[T]]:
    """Shuffled mini-batches with a fresh order every epoch (the last incomplete batch is dropped).

    Args:
        examples: Anything indexable (SFT examples, preference pairs).
        batch_size: Items per batch.
        seed: Seed of the private shuffling RNG.
        epochs: Passes over the data.

    Yields:
        Lists of ``batch_size`` items.
    """
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            yield [examples[i] for i in order[start:start + batch_size]]


def check_curriculum(curriculum: str | None) -> None:
    """Validates an SFT ``"curriculum"`` setting.

    Args:
        curriculum: ``None`` / ``"none"`` (shuffled, the default) or ``"length"`` (shortest first).

    Raises:
        ValueError: For any other value.
    """
    if curriculum not in CURRICULA:
        raise ValueError(f"unknown SFT curriculum {curriculum!r}; expected one of {CURRICULA}")


def curriculum_batches(examples: Sequence[Example], batch_size: int, seed: int, epochs: int = 1,
                       curriculum: str | None = None) -> Iterator[list[Example]]:
    """Mini-batches in the order a curriculum asks for.

    ``None`` / ``"none"`` is ``iterate_batches`` (a fresh shuffle every epoch). ``"length"`` sorts the
    examples by sequence length, shortest first, and serves them in that order every epoch (ties keep
    their file order; the last incomplete batch is dropped), so the model sees short, easy stories
    before long ones. The input sequence is not modified.

    Args:
        examples: ``(input_ids, labels)`` pairs.
        batch_size: Examples per batch.
        seed: Seed of the shuffle (unused by ``"length"``).
        epochs: Passes over the data.
        curriculum: ``None``, ``"none"`` or ``"length"``.

    Returns:
        An iterator over lists of ``batch_size`` examples.

    Raises:
        ValueError: If ``curriculum`` is unknown.
    """
    check_curriculum(curriculum)
    if curriculum in (None, "none"):
        return iterate_batches(examples, batch_size, seed, epochs)
    ordered = sorted(examples, key=lambda ex: len(ex[0]))
    starts = range(0, len(ordered) - batch_size + 1, batch_size)
    return (ordered[s:s + batch_size] for _ in range(epochs) for s in starts)


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over response tokens; position t predicts token t+1, as in pre-training.

    Labels are the input ids with -100 on prompt and padding positions (from ``collate_sft``), so
    they still need the one-token shift that the pre-training data gets from ``get_batch``. The
    log-softmax runs in float32 for stability under bf16 autocast.

    Args:
        logits: ``(B, T, V)`` model output.
        labels: ``(B, T)`` labels from ``collate_sft``.

    Returns:
        The scalar loss.
    """
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.size(-1)), shifted_labels.reshape(-1),
                           ignore_index=IGNORE_INDEX)


def count_response_tokens(labels: torch.Tensor) -> int:
    """Number of positions ``sft_loss`` averages over.

    Args:
        labels: ``(B, T)`` labels from ``collate_sft``.

    Returns:
        Count of shifted labels that are not ``IGNORE_INDEX``.
    """
    return int((labels[:, 1:] != IGNORE_INDEX).sum())
