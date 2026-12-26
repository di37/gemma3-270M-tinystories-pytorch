"""Turns the TinyStories dataset into the token files pre-training reads.

``data/processed_datasets/{train,validation}.bin`` each hold every story of a split as one flat
``uint16`` array of GPT-2 token ids (each story followed by ``<|endoftext|>``), which
``training.MemmapBatcher`` samples windows from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from data_processor.process import processor_gpt2_tokenizer

PROCESSED_DIR = "data/processed_datasets"
SPLITS = ("train", "validation")


@dataclass(frozen=True)
class TinyStoriesPreparer:
    """Download -> tokenize -> write one ``.bin`` file per split.

    Attributes:
        dataset_name: Hugging Face dataset id.
        out_dir: Directory of the ``<split>.bin`` files.
        processor: ``Dataset.map`` function returning ``{"ids", "len"}`` per story.
        num_proc: Worker processes for tokenizing.
        total_batches: Shards each split is written in (one memmap write per shard).
        splits: Splits the dataset is expected to have; preparation is skipped when all exist.
    """

    dataset_name: str = "roneneldan/TinyStories"
    out_dir: str = PROCESSED_DIR
    processor: Callable[[dict], dict] = processor_gpt2_tokenizer
    num_proc: int = 8
    total_batches: int = 1024
    splits: tuple[str, ...] = SPLITS

    def bin_path(self, split: str) -> Path:
        """Location of one split's token file.

        Args:
            split: Split name, e.g. ``"train"``.

        Returns:
            ``<out_dir>/<split>.bin``.
        """
        return Path(self.out_dir) / f"{split}.bin"

    def is_prepared(self) -> bool:
        """Checks for every split's token file.

        Returns:
            ``True`` if ``<out_dir>/<split>.bin`` exists for every split in ``splits``.
        """
        return all(self.bin_path(split).exists() for split in self.splits)

    def prepare(self) -> list[Path]:
        """Runs the whole pipeline unless every ``.bin`` file already exists.

        The check comes first, so a prepared machine never downloads the dataset again.

        Returns:
            The files written (empty when preparation was skipped).
        """
        if self.is_prepared():
            names = ", ".join(str(self.bin_path(s)) for s in self.splits)
            print(f"[data] {names} already exist; delete them to prepare the data again")
            return []
        tokenized = self.tokenize(self.download())
        return [self.write_split(split, dset) for split, dset in tokenized.items()]

    def download(self):
        """Loads the dataset (downloaded and cached by Hugging Face ``datasets`` on first use).

        Returns:
            A ``datasets.DatasetDict`` with a ``"text"`` column per split.
        """
        from datasets import load_dataset
        return load_dataset(self.dataset_name)

    def tokenize(self, dataset):
        """Tokenizes every story of every split in parallel.

        Args:
            dataset: ``DatasetDict`` with a ``"text"`` column.

        Returns:
            ``DatasetDict`` with ``"ids"`` and ``"len"`` columns instead of ``"text"``.
        """
        return dataset.map(
            self.processor,
            remove_columns=['text'],
            desc="tokenizing the splits",
            num_proc=self.num_proc,
        )

    def write_split(self, split: str, dset) -> Path:
        """Concatenates all ids of one split into a ``uint16`` memmap file.

        Args:
            split: Split name (the file name).
            dset: Tokenized split with ``"ids"`` and ``"len"`` columns; it needs at least
                ``total_batches`` rows, since it is written in that many shards.

        Returns:
            The written file.
        """
        # concatenate all the ids in each dataset into one large file we can use for training
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = self.bin_path(split)
        filename.parent.mkdir(parents=True, exist_ok=True)
        dtype = np.uint16  # (can do since enc.max_token_value == 50256 is < 2**16)
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))

        idx = 0
        for batch_idx in tqdm(range(self.total_batches), desc=f'writing {filename}'):
            # Batch together samples for faster write
            batch = dset.shard(num_shards=self.total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            # Write into mmap
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()
        return filename
