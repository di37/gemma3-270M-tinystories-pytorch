"""Random training windows from the token files written by ``01_data_preparation.py``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROCESSED_DIR = "data/processed_datasets"

# Some functions from https://github.com/karpathy/nanoGPT/blob/master/train.py with slight modifications
# block size = context window


@dataclass(frozen=True)
class MemmapBatcher:
    """Samples ``(input, target)`` windows from ``<data_dir>/{train,validation}.bin``.

    Attributes:
        block_size: Tokens per window (the training context).
        batch_size: Windows per batch.
        device: Device the batch is moved to.
        device_type: ``"cuda"`` enables pinned-memory, non-blocking copies.
        data_dir: Directory of the ``.bin`` files.
    """

    block_size: int
    batch_size: int
    device: str = "cpu"
    device_type: str = "cpu"
    data_dir: str = PROCESSED_DIR

    def path(self, split: str) -> Path:
        """The token file of a split: ``"train"`` -> ``train.bin``, anything else -> ``validation.bin``.

        Args:
            split: ``"train"`` or ``"val"``.

        Returns:
            Path of the ``.bin`` file.
        """
        return Path(self.data_dir) / ("train.bin" if split == "train" else "validation.bin")

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Draws ``batch_size`` random windows; the targets are the inputs shifted by one token.

        Start positions come from ``torch.randint`` on the default generator, so a seed (and the RNG
        state saved for resume) fixes the batches.

        Args:
            split: ``"train"`` or ``"val"``.

        Returns:
            ``(x, y)``, two ``int64`` tensors of shape ``(batch_size, block_size)`` on ``device``.
        """
        # We recreate np.memmap every batch to avoid a memory leak, as per
        # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
        data = np.memmap(self.path(split), dtype=np.uint16, mode='r')
        ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i + self.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + self.block_size]).astype(np.int64)) for i in ix])
        if self.device_type == 'cuda':
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            x, y = x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y
