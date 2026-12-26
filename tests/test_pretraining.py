"""Pre-training classes: TinyStoriesPreparer, MemmapBatcher, LossEstimator and PreTrainer."""
import json

import numpy as np
import pytest
import torch

from alignment_fixtures import TINY_CONFIG


def _write_bins(directory, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        rng.integers(0, 50257, n, dtype=np.uint16).tofile(directory / f"{split}.bin")
    return directory


# ---------- data preparation ----------

class _FakeSplit:
    """Just enough of a tokenized datasets.Dataset for write_split."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        return [len(r) for r in self.rows] if key == "len" else [np.array(r) for r in self.rows]

    def shard(self, num_shards, index, contiguous):
        size = len(self.rows) // num_shards
        return _FakeSplit(self.rows[index * size:(index + 1) * size])

    def with_format(self, _fmt):
        return self


def test_preparer_skips_everything_when_both_bins_exist(tmp_path, monkeypatch, capsys):
    from data_processor import TinyStoriesPreparer
    preparer = TinyStoriesPreparer(out_dir=str(_write_bins(tmp_path)))
    monkeypatch.setattr(TinyStoriesPreparer, "download", lambda self: pytest.fail("must not download"))
    assert preparer.is_prepared() and preparer.prepare() == []
    assert "already exist" in capsys.readouterr().out


def test_preparer_needs_both_bins(tmp_path):
    from data_processor import TinyStoriesPreparer
    (tmp_path / "train.bin").write_bytes(b"")
    assert not TinyStoriesPreparer(out_dir=str(tmp_path)).is_prepared()


def test_write_split_concatenates_all_ids_as_uint16(tmp_path):
    from data_processor import TinyStoriesPreparer
    rows = [[i, i + 1, 50256] for i in range(8)]
    preparer = TinyStoriesPreparer(out_dir=str(tmp_path), total_batches=4)
    path = preparer.write_split("validation", _FakeSplit(rows))
    assert path == tmp_path / "validation.bin"
    assert np.fromfile(path, dtype=np.uint16).tolist() == [t for r in rows for t in r]


# ---------- batches and loss ----------

def test_memmap_batcher_targets_are_inputs_shifted_by_one(tmp_path):
    from training import MemmapBatcher
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "train.bin")         # token value = position
    (np.arange(1000, dtype=np.uint16) + 2000).tofile(tmp_path / "validation.bin")
    batcher = MemmapBatcher(block_size=16, batch_size=3, data_dir=str(tmp_path))
    torch.manual_seed(0)
    x, y = batcher.get_batch("train")
    assert x.shape == y.shape == (3, 16) and x.dtype == torch.int64
    assert torch.equal(x, x[:, :1] + torch.arange(16)) and torch.equal(y, x + 1)
    x_val, _ = batcher.get_batch("val")
    assert bool((x_val >= 2000).all())                                     # anything but "train" is validation


def test_loss_estimator_averages_both_splits_and_restores_train_mode(tmp_path):
    from alignment_fixtures import tiny_model
    from core.runtime import Runtime
    from training import LossEstimator, MemmapBatcher
    batcher = MemmapBatcher(block_size=8, batch_size=2, data_dir=str(_write_bins(tmp_path)))
    model = tiny_model().train()
    losses = LossEstimator(batcher, eval_iters=3, runtime=Runtime("cpu", "float32")).estimate_loss(model)
    assert set(losses) == {"train", "val"} and all(v.ndim == 0 for v in losses.values())
    assert model.training


# ---------- the training loop ----------

def _tiny_trainer(tmp_path, max_iters=12):
    from core.config import TrainingConfig
    from core.runtime import Runtime
    from training import MemmapBatcher, PreTrainer, TrainingCheckpoint
    cfg = TrainingConfig(learning_rate=1e-3, max_iters=max_iters, warmup_steps=4, min_lr=1e-4, eval_iters=4,
                         batch_size=2, block_size=16, gradient_accumulation_steps=2, logger="local")
    model_cfg = {**TINY_CONFIG, "context_length": 32}
    models = tmp_path / "models"
    return PreTrainer.from_config(
        cfg, model_cfg, Runtime("cpu", "float32"), checkpoint=TrainingCheckpoint(models / "training_state.pt"),
        best_model_path=str(models / "best.pt"), batcher=MemmapBatcher(16, 2, data_dir=str(_write_bins(tmp_path))),
        log_path=str(models / "log.jsonl"))


def test_pre_trainer_logs_saves_best_weights_and_marks_the_run_finished(tmp_path, capsys):
    trainer = _tiny_trainer(tmp_path)
    (tmp_path / "models").mkdir()
    trainer.train()
    lines = [json.loads(line) for line in (tmp_path / "models" / "log.jsonl").read_text().splitlines()]
    assert sum("batch_loss" in r for r in lines) == 12 and sum("grad_norm" in r for r in lines) == 6
    assert [r["epoch"] for r in lines if "val_loss" in r] == [4, 8]
    assert (tmp_path / "models" / "best.pt").exists()
    saved = torch.load(tmp_path / "models" / "training_state.pt", weights_only=False)
    assert saved["epoch"] == 11 and len(saved["validation_loss_list"]) == 2
    assert trainer.scheduler.last_epoch == 6            # one scheduler step per optimizer update
    assert "Epoch 4: train loss" in capsys.readouterr().out

    again = _tiny_trainer(tmp_path)
    again.train()
    assert "already finished all 12 micro-batches" in capsys.readouterr().out


def test_pre_trainer_does_not_change_the_model_config(tmp_path):
    from core.config import TrainingConfig
    from core.runtime import Runtime
    from training import PreTrainer
    model_cfg = {**TINY_CONFIG, "context_length": 32}
    before = dict(model_cfg)
    cfg = TrainingConfig(learning_rate=1e-3, max_iters=2, warmup_steps=1, min_lr=1e-4, eval_iters=1,
                         batch_size=1, block_size=8, gradient_accumulation_steps=1)
    trainer = PreTrainer.from_config(cfg, model_cfg, Runtime("cpu", "float32"))
    assert model_cfg == before and trainer.model.tok_emb.weight.dtype == torch.float32
