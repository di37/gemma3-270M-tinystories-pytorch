"""What masking every 50256 (instead of masking by position) would lose (SFT chapter, exercise 3).

Padding uses the same id as end-of-text, so masking by id also removes the real end-of-text labels and
the model would never be trained to stop.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/mask_by_id.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, require

from alignment.data.instruct import PAD_ID, get_tokenizer, load_records
from alignment.data.sft import collate_sft, encode_examples


def main() -> None:
    """Prints labelled positions and end-of-text labels for both masking rules."""
    path = require(TRAIN_FILE)
    records = load_records(path, skip=8941, limit=1) + load_records(path, skip=5437, limit=1)
    ids, labels = collate_sft(encode_examples(get_tokenizer(), records, 384)[0])
    by_id = labels.clone()
    by_id[ids == PAD_ID] = -100                    # the WRONG way: mask every 50256
    for name, lab in (("by position", labels), ("by id", by_id)):
        print(name, "| labelled per row", (lab != -100).sum(1).tolist(),
              "| end-of-text labels", int((lab == PAD_ID).sum()))


if __name__ == "__main__":
    main()
