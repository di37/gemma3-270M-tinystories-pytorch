"""Crash-safe checkpoint writing shared by pre-training and every alignment stage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def atomic_torch_save(obj: Any, path: str | os.PathLike) -> Path:
    """Saves ``obj`` with ``torch.save`` without ever leaving a half-written file at ``path``.

    The object is written to ``<path>.tmp`` first and then renamed over ``path``. A rename within one
    directory is atomic, so after a crash or a full disk ``path`` still holds the last good file.

    Args:
        obj: Anything ``torch.save`` accepts (a state dict, a dict of state dicts, ...).
        path: Destination file. Missing parent directories are created.

    Returns:
        The destination as a ``Path``.

    Raises:
        Exception: Whatever ``torch.save`` or the rename raised; the temporary file is removed first.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path
