"""Preference pairs for the reward model, built automatically from Instruct records.

For each record the "chosen" response is the record's own story. The "rejected" one is a damaged
version, picked by a configurable mix of three kinds:

* ``other_story``: a different record's story, fluent but ignoring the prompt's words and summary.
* ``truncated``: the same story cut at a random sentence boundary, so it has no ending.
* ``shuffled``: the same sentences in a random order, so it has no coherent plot.

Each kind teaches the reward model one thing a good story needs (relevance, an ending, coherence).
"""

from __future__ import annotations

import random
import re

import tiktoken
import torch

from alignment.data.instruct import PAD_ID, encode_prompt, encode_response

# A sentence ends with . ! or ? (optionally followed by a closing quote) and the next one starts with a
# capital letter or an opening quote. The capturing group keeps the whitespace (spaces or newlines)
# between sentences, so a story can be put back together with its original layout.
_BOUNDARY = r"(?:(?<=[.!?])|(?<=[.!?][\"']))(\s+)(?=[\"'A-Z])"

KINDS = ("other_story", "truncated", "shuffled")


def _sentences_and_gaps(story: str) -> tuple[list[str], list[str]]:
    """Sentences and the whitespace between consecutive sentences (one fewer than sentences)."""
    parts = re.split(_BOUNDARY, story.strip())
    return parts[0::2], parts[1::2]


def split_sentences(story: str) -> list[str]:
    """The story's sentences, in order.

    Args:
        story: Story text.

    Returns:
        Sentences without the whitespace between them.
    """
    return _sentences_and_gaps(story)[0]


def _join(sentences: list[str], gaps: list[str]) -> str:
    """Puts sentences back together with the given separators (``len(gaps) == len(sentences) - 1``)."""
    text = sentences[0]
    for gap, sentence in zip(gaps, sentences[1:], strict=True):
        text += gap + sentence
    return text


def truncate_story(story: str, rng: random.Random) -> str | None:
    """The first k sentences (1 <= k < n), keeping the original whitespace.

    Args:
        story: Story text.
        rng: Random source for k.

    Returns:
        The shortened story, or ``None`` for a one-sentence story.
    """
    sentences, gaps = _sentences_and_gaps(story)
    if len(sentences) < 2:
        return None
    keep = rng.randint(1, len(sentences) - 1)
    return _join(sentences[:keep], gaps[:keep - 1])


def shuffle_story(story: str, rng: random.Random, attempts: int = 10) -> str | None:
    """The same sentences in another order, original whitespace kept.

    Args:
        story: Story text.
        rng: Random source for the permutation.
        attempts: Random permutations to try before falling back to a rotation.

    Returns:
        The shuffled story, or ``None`` if no other order exists.
    """
    sentences, gaps = _sentences_and_gaps(story)
    if len(set(sentences)) < 2:
        return None
    for _ in range(attempts):
        order = rng.sample(sentences, len(sentences))
        if order != sentences:
            return _join(order, gaps)
    return _join(sentences[1:] + sentences[:1], gaps)   # rotate: guaranteed different


def other_story(records: list[dict], index: int, rng: random.Random, attempts: int = 10) -> str:
    """A story from another record that differs from ``records[index]``'s story.

    Args:
        records: All records of the slice.
        index: The record the rejection is for.
        rng: Random source.
        attempts: Random draws before falling back to a scan.

    Returns:
        A different story.

    Raises:
        ValueError: If every record has the same story.
    """
    own = records[index]["story"]
    for _ in range(attempts):
        candidate = records[rng.randrange(len(records))]["story"]
        if candidate != own:
            return candidate
    for record in records:   # rare: many identical stories; fall back to a scan
        if record["story"] != own:
            return record["story"]
    raise ValueError("every record has the same story; cannot build an other_story rejection")


def build_pair(records: list[dict], index: int, rng: random.Random, mix: dict[str, float]) -> dict:
    """One preference pair for ``records[index]``.

    Args:
        records: All records of the slice.
        index: The record to pair.
        rng: Random source for the kind and the damage.
        mix: Relative weight of each rejection kind (see ``KINDS``).

    Returns:
        ``{"record", "chosen", "rejected", "kind"}``; falls back to ``other_story`` when the drawn
        kind is impossible (e.g. truncating a one-sentence story).
    """
    kinds = [k for k in KINDS if mix.get(k, 0) > 0]
    kind = rng.choices(kinds, weights=[mix[k] for k in kinds])[0]
    story = records[index]["story"]
    rejected = {"truncated": truncate_story, "shuffled": shuffle_story}.get(kind, lambda s, r: None)(story, rng)
    if rejected is None:
        kind, rejected = "other_story", other_story(records, index, rng)
    return {"record": records[index], "chosen": story, "rejected": rejected, "kind": kind}


def build_pairs(records: list[dict], rng: random.Random, mix: dict[str, float]) -> list[dict]:
    """``build_pair`` for every record, in order.

    Args:
        records: All records of the slice.
        rng: One random source shared by all pairs.
        mix: Relative weight of each rejection kind.

    Returns:
        One pair per record.
    """
    return [build_pair(records, i, rng, mix) for i in range(len(records))]


def encode_pair(enc: tiktoken.Encoding, pair: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    """Token ids of the chosen and the rejected sequence, sharing the prompt.

    Dropping (instead of cutting) matters: a cut chosen story and its truncated twin could become
    identical token sequences, which no reward model can rank.

    Args:
        enc: The GPT-2 tokenizer.
        pair: A pair from ``build_pair``.
        max_len: Longest allowed sequence.

    Returns:
        ``(chosen_ids, rejected_ids)``, or ``None`` when either does not fit in ``max_len``.
    """
    prompt = encode_prompt(enc, pair["record"])
    chosen = prompt + encode_response(enc, pair["chosen"])
    rejected = prompt + encode_response(enc, pair["rejected"])
    if max(len(chosen), len(rejected)) > max_len:
        return None
    return chosen, rejected


def collate_pairs(encoded: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pads pairs into one batch with every chosen row first.

    Args:
        encoded: ``[(chosen_ids, rejected_ids), ...]`` of length B.

    Returns:
        ``(input_ids, attention_mask)``, each ``(2B, T)``; rows ``:B`` are chosen, ``B:`` rejected.
    """
    rows = [c for c, _ in encoded] + [r for _, r in encoded]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows], dtype=torch.long)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.long)
    return ids, mask
