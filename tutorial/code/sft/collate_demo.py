"""A real SFT batch of two examples: right padding and the -100 labels on prompt and padding (SFT chapter).

Records 8,941 and 5,437, encoded with ``encode_examples`` (max_len 384) and padded by ``collate_sft``.
For each row: the two positions before the response, its first two positions, and the end of the row
with the real end-of-text and the padding after it.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/collate_demo.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, require

from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.sft import collate_sft, encode_examples


def main() -> None:
    """Prints the batch shape and a few positions of each row with their id, label and text."""
    enc = get_tokenizer()
    path = require(TRAIN_FILE)
    records = load_records(path, skip=8941, limit=1) + load_records(path, skip=5437, limit=1)
    examples, dropped = encode_examples(enc, records, max_len=384)
    ids, labels = collate_sft(examples)
    print("batch", tuple(ids.shape), "| dropped", dropped)
    for row, (x, y) in enumerate(examples):
        start = y.count(-100)                      # first response position
        print(f"row {row}: {len(x)} real tokens, prompt {start}, {int((labels[row] != -100).sum())} with a label")
        for t in [start - 2, start - 1, start, start + 1, *range(len(x) - 2, min(len(x) + 3, ids.shape[1]))]:
            print(f"  pos {t:2d}  id {int(ids[row, t]):5d}  label {int(labels[row, t]):5d}  "
                  f"{enc.decode([int(ids[row, t])])!r}")


if __name__ == "__main__":
    main()
