"""Two parsed TinyStories-Instruct records, the prompt built from one, and how its response ends (SFT chapter).

Records 8,941 and 5,437 of the train file (counting from 0); the second is one whose Summary comes after
the story in the file. Then ``format_prompt`` and the last characters of ``format_response``, and why
``encode_response`` appends the id 50256 instead of encoding the text ``<|endoftext|>``.

Run from the repository root (the Instruct files are downloaded by the first 04-08 run)::

    .venv/bin/python tutorial/code/sft/records_and_prompt.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TRAIN_FILE, require

from alignment.data.instruct import encode_response, format_prompt, format_response, get_tokenizer, load_records


def main() -> None:
    """Prints the two records, the prompt, the response's end and the two encodings of end-of-text."""
    path = require(TRAIN_FILE)
    quake = load_records(path, skip=8941, limit=1)[0]   # the 8,942nd record
    pot = load_records(path, skip=5437, limit=1)[0]
    print(quake)
    print(pot)
    print("-----")
    print(format_prompt(quake))
    print(repr(format_response(quake["story"])[-40:]))
    print("-----")
    enc = get_tokenizer()
    print(enc.encode_ordinary("<|endoftext|>"))    # the literal text, split into 7 ordinary pieces
    print(encode_response(enc, "The end."))        # what the repo does instead


if __name__ == "__main__":
    main()
