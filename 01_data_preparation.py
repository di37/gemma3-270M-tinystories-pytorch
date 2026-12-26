"""Stage 1: download TinyStories and write the GPT-2 token files pre-training reads.

Writes ``data/processed_datasets/train.bin`` and ``validation.bin`` (``uint16`` token ids, one
``<|endoftext|>`` after every story). Skips everything, including the download, when both files exist;
delete them to prepare the data again.

Usage:  python 01_data_preparation.py
"""

from data_processor import TinyStoriesPreparer


def main() -> None:
    """Prepares the data with the default settings."""
    TinyStoriesPreparer().prepare()


if __name__ == "__main__":
    main()
