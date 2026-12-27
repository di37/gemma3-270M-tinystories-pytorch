"""The repository's tokenizer function on a two-sentence story (data chapter, Run it).

``processor_gpt2_tokenizer`` is what ``01_data_preparation.py`` maps over TinyStories; it appends one
end-of-text id (50256).

Run from the repository root::

    .venv/bin/python tutorial/code/data/processor_demo.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

from data_processor import processor_gpt2_tokenizer


def main() -> None:
    """Prints the ids and length the function returns."""
    print(processor_gpt2_tokenizer({"text": "Tom had a red ball. He was happy."}))


if __name__ == "__main__":
    main()
