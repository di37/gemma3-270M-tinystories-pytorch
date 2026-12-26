import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Preference pairs for the reward model, built automatically from Instruct records.
#
# For each record the "chosen" response is the record's own story. The "rejected" one is a damaged
# version, picked by a configurable mix of three kinds:
#   other_story - a different record's story: fluent, but ignores the prompt's words and summary
#   truncated   - the same story cut at a random sentence boundary: no ending
#   shuffled    - the same sentences in a random order: no coherent plot
# Each kind teaches the reward model one thing a good story needs (relevance, an ending, coherence).

import re

import torch

from alignment.instruct import PAD_ID, encode_prompt, encode_response

# A sentence ends with . ! or ? (optionally followed by a closing quote) and the next one starts with a
# capital letter or an opening quote. The capturing group keeps the whitespace (spaces or newlines)
# between sentences, so a story can be put back together with its original layout.
_BOUNDARY = r"(?:(?<=[.!?])|(?<=[.!?][\"']))(\s+)(?=[\"'A-Z])"

KINDS = ("other_story", "truncated", "shuffled")


def _sentences_and_gaps(story):
    parts = re.split(_BOUNDARY, story.strip())
    return parts[0::2], parts[1::2]   # sentences, the whitespace between consecutive sentences


def split_sentences(story):
    return _sentences_and_gaps(story)[0]


def _join(sentences, gaps):
    text = sentences[0]
    for gap, sentence in zip(gaps, sentences[1:]):
        text += gap + sentence
    return text


def truncate_story(story, rng):
    """The first k sentences (1 <= k < n), or None for a one-sentence story."""
    sentences, gaps = _sentences_and_gaps(story)
    if len(sentences) < 2:
        return None
    keep = rng.randint(1, len(sentences) - 1)
    return _join(sentences[:keep], gaps[:keep - 1])


def shuffle_story(story, rng, attempts=10):
    """The same sentences in another order, original whitespace kept; None if no other order exists."""
    sentences, gaps = _sentences_and_gaps(story)
    if len(set(sentences)) < 2:
        return None
    for _ in range(attempts):
        order = rng.sample(sentences, len(sentences))
        if order != sentences:
            return _join(order, gaps)
    return _join(sentences[1:] + sentences[:1], gaps)   # rotate: guaranteed different


def other_story(records, index, rng, attempts=10):
    """A story from another record that differs from records[index]'s story."""
    own = records[index]["story"]
    for _ in range(attempts):
        candidate = records[rng.randrange(len(records))]["story"]
        if candidate != own:
            return candidate
    for record in records:   # rare: many identical stories; fall back to a scan
        if record["story"] != own:
            return record["story"]
    raise ValueError("every record has the same story; cannot build an other_story rejection")


def build_pair(records, index, rng, mix):
    """{record, chosen, rejected, kind}. Falls back to other_story when the kind is impossible."""
    kinds = [k for k in KINDS if mix.get(k, 0) > 0]
    kind = rng.choices(kinds, weights=[mix[k] for k in kinds])[0]
    story = records[index]["story"]
    rejected = {"truncated": truncate_story, "shuffled": shuffle_story}.get(kind, lambda s, r: None)(story, rng)
    if rejected is None:
        kind, rejected = "other_story", other_story(records, index, rng)
    return {"record": records[index], "chosen": story, "rejected": rejected, "kind": kind}


def build_pairs(records, rng, mix):
    return [build_pair(records, i, rng, mix) for i in range(len(records))]


def encode_pair(enc, pair, max_len):
    """(chosen_ids, rejected_ids) sharing the prompt, or None when either does not fit in max_len.

    Dropping (instead of cutting) matters: a cut chosen story and its truncated twin could become
    identical token sequences, which no reward model can rank.
    """
    prompt = encode_prompt(enc, pair["record"])
    chosen = prompt + encode_response(enc, pair["chosen"])
    rejected = prompt + encode_response(enc, pair["rejected"])
    if max(len(chosen), len(rejected)) > max_len:
        return None
    return chosen, rejected


def collate_pairs(encoded):
    """[(chosen, rejected), ...] -> input_ids (2B, T) with chosen rows first, and the attention mask."""
    rows = [c for c, _ in encoded] + [r for _, r in encoded]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows], dtype=torch.long)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.long)
    return ids, mask

