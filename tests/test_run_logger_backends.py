"""RunLogger backends: auto keeps its old choice, tensorboard writes events next to the JSONL log."""
import builtins
import json

import pytest
import torch


def _scalars(event_dir):
    """Every scalar tag -> [(step, value)] in a TensorBoard event directory."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0, "histograms": 0})
    acc.Reload()
    return acc, {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_backends_list_and_explicit_choices():
    from core.run_logger import BACKENDS, choose_backend
    assert BACKENDS == ("auto", "wandb", "local", "tensorboard")
    for name in ("wandb", "local", "tensorboard"):
        assert choose_backend(name) == name


def test_auto_never_picks_tensorboard(monkeypatch):
    from core import run_logger
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(run_logger, "_netrc_has_wandb", lambda: False)
    assert run_logger.choose_backend("auto") == "local"


def test_tensorboard_dir_sits_next_to_the_jsonl_log(tmp_path):
    from core.run_logger import RunLogger
    run = RunLogger(backend="tensorboard", log_path=tmp_path / "models" / "sft_log.jsonl")
    assert run.tensorboard_dir == tmp_path / "models" / "tensorboard" / "sft_log"


def test_tensorboard_backend_writes_scalars_and_the_jsonl_log(tmp_path, capsys):
    from core.run_logger import RunLogger
    log_path = tmp_path / "sft_log.jsonl"
    with RunLogger(backend="tensorboard", log_path=log_path, config={"lr": 1e-4}) as run:
        run.log({"loss": torch.tensor(2.5), "lr": 1e-4, "note": "text", "bad": float("nan")}, step=3)
        run.log({"loss": 2.0}, step=4)
    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert lines[0] == {"config": {"lr": 1e-4}}
    assert lines[1] == {"step": 3, "loss": 2.5, "lr": 1e-4, "note": "text", "bad": None}
    _, scalars = _scalars(tmp_path / "tensorboard" / "sft_log")
    assert sorted(scalars) == ["loss", "lr"]          # strings and non-finite values are skipped
    assert scalars["loss"] == [(3, 2.5), (4, 2.0)]
    assert "TensorBoard" in capsys.readouterr().out


def test_tensorboard_histograms(tmp_path):
    from core.run_logger import RunLogger
    with RunLogger(backend="tensorboard", log_path=tmp_path / "log.jsonl") as run:
        run.log_histogram("layer0/q", torch.randn(100), step=0)
    acc, _ = _scalars(tmp_path / "tensorboard" / "log")
    assert acc.Tags()["histograms"] == ["layer0/q"]


def test_local_backend_ignores_histograms_and_keeps_its_output(tmp_path, capsys):
    from core.run_logger import RunLogger
    log_path = tmp_path / "log.jsonl"
    with RunLogger(backend="local", log_path=log_path) as run:
        run.log_histogram("q", torch.randn(10), step=0)
        run.log({"loss": 1.0}, step=1)
    assert len(log_path.read_text().splitlines()) == 2
    assert not (tmp_path / "tensorboard").exists()
    assert capsys.readouterr().out == f"[logger] W&B not configured; logging to {log_path}\n"


def test_missing_tensorboard_fails_with_an_install_hint(tmp_path, monkeypatch):
    from core.run_logger import RunLogger
    real_import = builtins.__import__

    def no_tensorboard(name, *args, **kwargs):
        if name.startswith("torch.utils.tensorboard") or name.startswith("tensorboard"):
            raise ImportError("No module named 'tensorboard'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tensorboard)
    with pytest.raises(ImportError, match="pip install tensorboard"):
        with RunLogger(backend="tensorboard", log_path=tmp_path / "log.jsonl"):
            pass
