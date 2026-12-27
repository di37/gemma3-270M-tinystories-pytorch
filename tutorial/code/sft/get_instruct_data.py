"""Downloads the two TinyStories-Instruct text files if they are missing, and reports their size (SFT chapter).

The alignment scripts (``04_sft.py`` to ``08_evaluate.py``) download the files on first use through
``alignment.data.instruct.data_file``; this script calls the same function, so you can look at the data
before you train anything. The train file is 2.7 GB and the valid file 27 MB; once they exist, nothing
is downloaded again.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/get_instruct_data.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, VALID_FILE

from alignment.data.instruct import data_file

SPLITS = (("train", TRAIN_FILE), ("valid", VALID_FILE))


def main() -> None:
    """Makes sure both files exist and prints each one's path and size."""
    for split, path in SPLITS:
        found = data_file(path, split)
        print(f"{split}: {found} ({found.stat().st_size / 1e6:,.1f} MB)")


if __name__ == "__main__":
    main()
