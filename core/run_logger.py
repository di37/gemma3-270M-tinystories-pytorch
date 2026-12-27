"""Run logging for every stage: a local JSONL file always, plus Weights & Biases when available.

``wandb.login()`` stops at an interactive prompt without an account, which also hangs background
runs (FIXES.md section 5). ``RunLogger`` therefore only uses W&B when it is installed and you are
logged in. Every backend writes the local file (one JSON object per line), so the same
``train_log.jsonl`` exists whether or not you use W&B.

``logger: "tensorboard"`` (never picked by ``"auto"``) writes the same JSONL file plus TensorBoard
event files in ``<log dir>/tensorboard/<log name>/``, so every stage shows up under one
``tensorboard --logdir data/models/tensorboard``.
"""

from __future__ import annotations

import json
import math
import netrc
import os
from pathlib import Path
from typing import Any

BACKENDS = ("auto", "wandb", "local", "tensorboard")
TENSORBOARD_SUBDIR = "tensorboard"


def _netrc_has_wandb() -> bool:
    """Whether ``~/.netrc`` holds W&B credentials (what ``wandb login`` writes)."""
    try:
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def choose_backend(requested: str = "auto") -> str:
    """Resolves the logging backend.

    Args:
        requested: ``"wandb"``, ``"local"``, ``"tensorboard"``, or ``"auto"`` (W&B only when it is
            installed and credentials exist, so a run never stops at a login prompt; otherwise local).

    Returns:
        ``"wandb"``, ``"local"`` or ``"tensorboard"``.

    Raises:
        ValueError: If ``requested`` is not one of ``BACKENDS``.
    """
    if requested not in BACKENDS:
        raise ValueError(f"logger must be one of {BACKENDS}, got {requested!r}")
    if requested != "auto":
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


def _is_scalar(value: Any) -> bool:
    """Whether a logged value (after ``_plain``) is a finite number TensorBoard can plot."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _summary_writer(log_dir: Path) -> Any:
    """Opens a TensorBoard ``SummaryWriter``, importing it only when the backend is used.

    Raises:
        ImportError: If the ``tensorboard`` package is not installed.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as err:
        raise ImportError("logger 'tensorboard' needs the tensorboard package: pip install tensorboard") from err
    return SummaryWriter(log_dir=str(log_dir))


class RunLogger:
    """Logs metrics to a JSONL file, and also to Weights & Biases when available.

    Usage mirrors W&B::

        with RunLogger(project="gemma3-sft", config=cfg) as run:
            run.watch(model)
            run.log({"loss": 2.5}, step=10)

    The local file starts with ``{"config": ...}``, followed by one ``{"step": n, ...metrics}`` line
    per ``log`` call.

    The ``"tensorboard"`` backend writes that same file and also sends every numeric metric to
    TensorBoard event files in ``tensorboard_dir``.

    Attributes:
        backend: The resolved backend, ``"wandb"``, ``"local"`` or ``"tensorboard"``.
        resume: Append to the local log / resume the W&B run instead of starting over.
        project: W&B project name.
        config: Settings recorded with the run (a copy of what was passed).
        log_path: The local JSONL file.
        tensorboard_dir: Event directory of the ``"tensorboard"`` backend,
            ``<log_path dir>/tensorboard/<log_path stem>``.
    """

    def __init__(self, backend: str = "auto", project: str | None = None, config: dict | None = None,
                 log_path: str | os.PathLike = "data/models/train_log.jsonl", resume: bool = False) -> None:
        """Initialises the logger; nothing is opened until the ``with`` block starts.

        Args:
            backend: ``"auto"``, ``"wandb"``, ``"local"`` or ``"tensorboard"``.
            project: W&B project name.
            config: Settings to record with the run.
            log_path: The local JSONL file, written by every backend.
            resume: Continue an earlier run (append to the file / W&B ``resume="allow"``).
        """
        self.backend = choose_backend(backend)
        self.resume = resume
        self.project, self.config, self.log_path = project, dict(config or {}), Path(log_path)
        self.tensorboard_dir = self.log_path.parent / TENSORBOARD_SUBDIR / self.log_path.stem
        self._run, self._file, self._writer = None, None, None

    def __enter__(self) -> RunLogger:
        """Opens the local file and writes the config line; also starts the W&B run or TensorBoard writer.

        Returns:
            The logger itself.

        Raises:
            ImportError: If the ``"tensorboard"`` backend is used without the tensorboard package.
        """
        if self.backend == "wandb":
            import wandb
            wandb.login()
            self._run = wandb.init(project=self.project, config=self.config, resume="allow" if self.resume else None)
            self._open_jsonl()
            print(f"[logger] logging to W&B and {self.log_path}")
            return self
        if self.backend == "tensorboard":
            self._writer = _summary_writer(self.tensorboard_dir)
        self._open_jsonl()
        if self._writer is None:
            print(f"[logger] W&B not configured; logging to {self.log_path}")
        else:
            print(f"[logger] logging to {self.log_path}; TensorBoard events in {self.tensorboard_dir}")
        return self

    def _open_jsonl(self) -> None:
        """Opens the local JSONL file (append when resuming) and writes the config line."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.log_path.open("a" if self.resume else "w")
        self._file.write(json.dumps({"config": self.config}) + "\n")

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
        plain = {k: _plain(v) for k, v in metrics.items()}
        self._file.write(json.dumps({"step": step, **plain}) + "\n")
        self._file.flush()
        if self._writer is not None:
            for name, value in plain.items():
                if _is_scalar(value):
                    self._writer.add_scalar(name, value, global_step=step)

    def log_histogram(self, name: str, values: Any, step: int) -> None:
        """Records the distribution of a tensor (TensorBoard and W&B; the JSONL file has no histograms).

        Args:
            name: Tag, e.g. ``"layer0_sliding/q"``.
            values: A tensor or array of any shape; it is flattened.
            step: The x-axis value.
        """
        if self._writer is not None:
            self._writer.add_histogram(name, values.detach().float().cpu(), global_step=step)
        elif self._run is not None:
            import wandb
            self._run.log({name: wandb.Histogram(values.detach().float().cpu().numpy())}, step=step)

    def __exit__(self, *exc: Any) -> bool:
        """Finishes the W&B run or closes the file and TensorBoard writer; never suppresses an exception.

        Returns:
            ``False``.
        """
        if self._run is not None:
            self._run.finish()
        if self._file is not None:
            self._file.close()
        if self._writer is not None:
            self._writer.close()
        return False
