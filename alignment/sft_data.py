import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Supervised fine-tuning data: prompt + response sequences whose loss counts only the response.
#
#   input_ids:  [Write a story. ... Story:][ Once upon a time ... The end.][EOS][PAD PAD]
#   labels:     [-100  -100  ...     -100][ Once upon a time ... The end.][EOS][-100 -100]
#
# -100 is F.cross_entropy's default ignore_index. The prompt is context, not something to imitate,
# and padding shares the id 50256 with the real end-of-text, so masking goes by *position*, never by id.

import random

import torch
import torch.nn.functional as F

from alignment.instruct import PAD_ID, encode_prompt, encode_response

IGNORE_INDEX = -100


def build_sft_example(prompt_ids, response_ids, max_len):
    """(input_ids, labels) as lists, or None when the example does not fit in max_len tokens.

    Over-long examples are dropped rather than cut, so every trained response keeps its end-of-text.
    """
    if len(prompt_ids) + len(response_ids) > max_len:
        return None
    input_ids = list(prompt_ids) + list(response_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)
    return input_ids, labels


def encode_examples(enc, records, max_len):
    """Records -> SFT examples. Returns (examples, number_dropped_for_length)."""
    examples = [build_sft_example(encode_prompt(enc, r), encode_response(enc, r["story"]), max_len) for r in records]
    kept = [e for e in examples if e is not None]
    return kept, len(examples) - len(kept)


def collate_sft(examples):
    """Right-pad a list of (input_ids, labels) to the longest one. Returns two (B, T) LongTensors."""
    width = max(len(ids) for ids, _ in examples)
    ids = [x + [PAD_ID] * (width - len(x)) for x, _ in examples]
    labels = [y + [IGNORE_INDEX] * (width - len(y)) for _, y in examples]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def iterate_batches(examples, batch_size, seed, epochs=1):
    """Shuffled mini-batches, a fresh order every epoch. Yields lists of examples."""
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            yield [examples[i] for i in order[start:start + batch_size]]


def sft_loss(logits, labels):
    """Mean cross-entropy over response tokens. Position t predicts token t+1, as in pre-training.

    Labels are the input ids with -100 on prompt and padding positions (from collate), so they still need
    the one-token shift that the pre-training data gets from get_batch; the log-softmax runs in float32
    for stability under bf16 autocast.
    """
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.size(-1)), shifted_labels.reshape(-1),
                           ignore_index=IGNORE_INDEX)
