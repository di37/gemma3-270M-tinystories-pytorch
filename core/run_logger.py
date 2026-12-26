"""Run logging for every stage: Weights & Biases when available, a local JSONL file otherwise.

``wandb.login()`` stops at an interactive prompt without an account, which also hangs background
runs (FIXES.md section 5). ``RunLogger`` therefore only uses W&B when it is installed and you are
logged in, and otherwise writes one JSON object per line.
"""

from __future__ import annotations

import json
import math
import netrc
import os
from pathlib import Path
from typing import Any

BACKENDS = ("auto", "wandb", "local")


def _netrc_has_wandb() -> bool:
    """Whether ``~/.netrc`` holds W&B credentials (what ``wandb login`` writes)."""
    try:
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def choose_backend(requested: str = "auto") -> str:
    """Resolves the logging backend.

    Args:
        requested: ``"wandb"``, ``"local"``, or ``"auto"`` (W&B only when it is installed and
            credentials exist, so a run never stops at a login prompt).

    Returns:
        ``"wandb"`` or ``"local"``.

    Raises:
        ValueError: If ``requested`` is not one of ``BACKENDS``.
    """
    if requested not in BACKENDS:
        raise ValueError(f"logger must be one of {BACKENDS}, got {requested!r}")
    if requested in ("wandb", "local"):
        return requested
    try:
        import wandb  # noqa: F401
    except ImportError:
        return "local"
    return "wandb" if os.environ.get("WANDB_API_KEY") or _netrc_has_wandb() else "local"


def _plain(value: Any) -> Any:
    """A JSON-safe value: Python numbers for tensors, ``None`` for inf/nan (strict JSON has neither)."""
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and not math.isfinite(value) else value


class RunLogger:
    """Logs metrics to Weights & Biases when available, otherwise to a JSONL file.

    Usage mirrors W&B::

        with RunLogger(project="gemma3-sft", config=cfg) as run:
            run.watch(model)
            run.log({"loss": 2.5}, step=10)

    The local file starts with ``{"config": ...}``, followed by one ``{"step": n, ...metrics}`` line
    per ``log`` call.

    Attributes:
        backend: The resolved backend, ``"wandb"`` or ``"local"``.
        resume: Append to the local log / resume the W&B run instead of starting over.
        project: W&B project name.
        config: Settings recorded with the run (a copy of what was passed).
        log_path: The local JSONL file.
    """

    def __init__(self, backend: str = "auto", project: str | None = None, config: dict | None = None,
                 log_path: str | os.PathLike = "data/models/train_log.jsonl", resume: bool = False) -> None:
        """Initialises the logger; nothing is opened until the ``with`` block starts.

        Args:
            backend: ``"auto"``, ``"wandb"`` or ``"local"``.
            project: W&B project name.
            config: Settings to record with the run.
            log_path: Local JSONL file used by the ``"local"`` backend.
            resume: Continue an earlier run (append to the file / W&B ``resume="allow"``).
        """
        self.backend = choose_backend(backend)
        self.resume = resume
        self.project, self.config, self.log_path = project, dict(config or {}), Path(log_path)
        self._run, self._file = None, None

    def __enter__(self) -> RunLogger:
        """Starts the W&B run, or opens the local file and writes the config line.

        Returns:
            The logger itself.
        """
        if self.backend == "wandb":
            import wandb
            wandb.login()
            self._run = wandb.init(project=self.project, config=self.config, resume="allow" if self.resume else None)
        else:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.log_path.open("a" if self.resume else "w")
            self._file.write(json.dumps({"config": self.config}) + "\n")
            print(f"[logger] W&B not configured; logging to {self.log_path}")
        return self

    def watch(self, model: Any, log_freq: int = 100) -> None:
        """Asks W&B to track gradients and parameters (no-op for the local backend).

        Args:
            model: The ``nn.Module`` to watch.
            log_freq: Log every ``log_freq`` steps.
        """
        if self._run is not None:
            self._run.watch(model, log_freq=log_freq)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Records one set of metrics.

        Args:
            metrics: Name -> value; tensors are converted to Python numbers.
            step: The x-axis value (micro-batch or optimizer step).
        """
        if self._run is not None:
            self._run.log(metrics, step=step)
        else:
            self._file.write(json.dumps({"step": step, **{k: _plain(v) for k, v in metrics.items()}}) + "\n")
            self._file.flush()

    def __exit__(self, *exc: Any) -> bool:
        """Finishes the W&B run or closes the file; never suppresses an exception.

        Returns:
            ``False``.
        """
        if self._run is not None:
            self._run.finish()
        if self._file is not None:
            self._file.close()
        return False
