"""How many SFT examples each ``max_len`` keeps (SFT chapter, experiment 1). Needs no model.

Over the SFT slice (the first 20,000 train records) and the 500 eval records, examples longer than
``max_len`` are dropped, not cut. Prints kept and dropped counts and the steps per epoch at batch 16.

Run from the repository root (a few seconds)::

    .venv/bin/python tutorial/code/sft/max_len_fit.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, VALID_FILE, require

from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.sft import encode_examples

SLICES = (("train", TRAIN_FILE, 20000), ("valid", VALID_FILE, 500))


def main() -> None:
    """Prints the counts for max_len 256, 384 and 512 on both slices."""
    enc = get_tokenizer()
    for name, path, n in SLICES:
        records = load_records(require(path), limit=n)
        for max_len in (256, 384, 512):
            kept, dropped = encode_examples(enc, records, max_len)
            print(f"{name} first {n:,}: max_len {max_len}: kept {len(kept):,}, dropped {dropped:,}"
                  f" -> {len(kept) // 16:,} steps at batch 16")


if __name__ == "__main__":
    main()
