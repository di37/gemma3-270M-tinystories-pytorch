"""With the W&B backend, ``RunLogger`` also keeps the local JSONL file (the tutorial reads it)."""

import json
import sys
import types

from core.run_logger import RunLogger


class _FakeRun:
    """Stands in for a ``wandb`` run and records what it receives."""

    def __init__(self) -> None:
        """Starts with no logged metrics."""
        self.logged, self.finished = [], False

    def log(self, metrics: dict, step: int) -> None:
        """Records one call.

        Args:
            metrics: The metrics.
            step: The step.
        """
        self.logged.append((step, metrics))

    def finish(self) -> None:
        """Marks the run finished."""
        self.finished = True


def _fake_wandb(monkeypatch) -> _FakeRun:
    """Installs a fake ``wandb`` module whose ``init`` returns one ``_FakeRun``.

    Args:
        monkeypatch: The pytest fixture.

    Returns:
        The fake run.
    """
    run = _FakeRun()
    module = types.SimpleNamespace(login=lambda: None, init=lambda **kwargs: run)
    monkeypatch.setitem(sys.modules, "wandb", module)
    return run


def test_wandb_backend_also_writes_the_local_file(monkeypatch, tmp_path):
    run = _fake_wandb(monkeypatch)
    path = tmp_path / "train_log.jsonl"
    with RunLogger("wandb", project="p", config={"lr": 0.1}, log_path=path) as logger:
        logger.log({"loss": 2.5}, step=3)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines == [{"config": {"lr": 0.1}}, {"step": 3, "loss": 2.5}]
    assert run.logged == [(3, {"loss": 2.5})] and run.finished


def test_wandb_backend_resume_appends(monkeypatch, tmp_path):
    _fake_wandb(monkeypatch)
    path = tmp_path / "train_log.jsonl"
    with RunLogger("wandb", config={}, log_path=path) as logger:
        logger.log({"loss": 1.0}, step=1)
    with RunLogger("wandb", config={}, log_path=path, resume=True) as logger:
        logger.log({"loss": 0.5}, step=2)
    steps = [json.loads(line).get("step") for line in path.read_text().splitlines()]
    assert steps == [None, 1, None, 2]
