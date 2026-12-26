import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

import json
import math
import netrc
from pathlib import Path


def _netrc_has_wandb() -> bool:
    try:
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def choose_backend(requested: str = "auto") -> str:
    """'wandb' or 'local'. 'auto' uses W&B only when it is installed and you are logged in,
    so a training run never stops at an interactive W&B login prompt."""
    if requested in ("wandb", "local"):
        return requested
    try:
        import wandb  # noqa: F401
    except ImportError:
        return "local"
    return "wandb" if os.environ.get("WANDB_API_KEY") or _netrc_has_wandb() else "local"


def _plain(value):
    """Python number for tensors; None for inf/nan, which strict JSON parsers reject."""
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and not math.isfinite(value) else value


class RunLogger:
    """Weights & Biases when available, otherwise one JSON object per line in log_path.

    Usage mirrors W&B:  with RunLogger(...) as run: run.watch(model); run.log({...}, step=n)
    """

    def __init__(self, backend="auto", project=None, config=None, log_path="data/models/train_log.jsonl", resume=False):
        self.backend = choose_backend(backend)
        self.resume = resume
        self.project, self.config, self.log_path = project, dict(config or {}), Path(log_path)
        self._run, self._file = None, None

    def __enter__(self):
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

    def watch(self, model, log_freq=100):
        if self._run is not None:
            self._run.watch(model, log_freq=log_freq)

    def log(self, metrics: dict, step: int):
        if self._run is not None:
            self._run.log(metrics, step=step)
        else:
            self._file.write(json.dumps({"step": step, **{k: _plain(v) for k, v in metrics.items()}}) + "\n")
            self._file.flush()

    def __exit__(self, *exc):
        if self._run is not None:
            self._run.finish()
        if self._file is not None:
            self._file.close()
        return False
