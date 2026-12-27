"""The ``"precision"`` key: validation, Runtime plumbing, the pre-training loop and loading bf16 checkpoints."""
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from alignment_fixtures import TINY_CONFIG, tiny_model

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("sft", "reward", "ppo", "grpo")
PRETRAIN_MODEL = {**TINY_CONFIG, "vocab_size": 64, "context_length": 32}   # the token files use ids 0-47


# ---------- the key in the shipped configs ----------

def _training_and_stage_configs():
    dirs = [ROOT / "config", *sorted((ROOT / "config" / "sizes").iterdir())]
    return [d / f"{name}_config.json" for d in dirs for name in ("training", *STAGES)]


def test_every_training_and_stage_config_ships_the_default_precision():
    paths = _training_and_stage_configs()
    assert len(paths) == 20
    assert all(json.loads(p.read_text())["precision"] == "autocast" for p in paths)


def test_training_config_reads_and_validates_precision(tmp_path):
    from core.config import TrainingConfig
    assert TrainingConfig.from_json("config/training_config.json").precision == "autocast"
    base = dict(learning_rate=1e-3, max_iters=2, warmup_steps=1, min_lr=1e-4, eval_iters=1, batch_size=1,
                block_size=8, gradient_accumulation_steps=1)
    assert TrainingConfig(**base).precision == "autocast"                   # older files without the key
    assert TrainingConfig(**base, precision="bf16_master").precision == "bf16_master"
    with pytest.raises(ValueError, match="precision must be one of"):
        TrainingConfig(**base, precision="fp16")
    path = tmp_path / "training_config.json"
    path.write_text(json.dumps({**base, "precision": "bf16"}))
    with pytest.raises(ValueError, match=f"{path}.*precision"):
        TrainingConfig.from_json(path)


def test_stage_configs_are_validated_when_loaded(tmp_path):
    import argparse

    from alignment.cli import load_stage
    path = tmp_path / "sft_config.json"
    path.write_text(json.dumps({"precision": "half"}))
    with pytest.raises(ValueError, match="precision must be one of"):
        load_stage(argparse.Namespace(config=str(path), device="cpu"))
    path.write_text(json.dumps({"precision": "bf16_master"}))
    _, runtime = load_stage(argparse.Namespace(config=str(path), device="cpu"))
    assert runtime.precision == "bf16_master"
    path.write_text(json.dumps({}))                       # e.g. the eval config: no key = autocast
    assert load_stage(argparse.Namespace(config=str(path), device="cpu"))[1].precision == "autocast"


# ---------- Runtime ----------

def test_runtime_default_is_unchanged():
    from core.runtime import Runtime
    rt = Runtime.resolve("cpu")
    assert (rt.device, rt.dtype, rt.param_dtype, rt.precision) == ("cpu", "float32", torch.float32, "autocast")
    assert rt.describe() == "[runtime] device=cpu dtype=float32 (weights float32)"
    assert isinstance(rt.autocast(), nullcontext)
    assert type(rt.build_optimizer([torch.nn.Parameter(torch.ones(1))], torch.optim.AdamW)) is torch.optim.AdamW


@pytest.mark.parametrize("precision", ["bf16_master", "bf16_pure"])
def test_runtime_bf16_modes(precision):
    from core.master_weights import MasterWeightOptimizer
    from core.runtime import Runtime
    rt = Runtime.resolve("cpu", precision=precision)
    assert (rt.dtype, rt.param_dtype, rt.uses_grad_scaler) == ("bfloat16", torch.bfloat16, False)
    assert isinstance(rt.autocast(), torch.autocast)       # fp32 for softmax / loss, also on the CPU
    assert f"precision={precision}" in rt.describe()
    opt = rt.build_optimizer([torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))], torch.optim.AdamW)
    assert isinstance(opt, MasterWeightOptimizer) == (precision == "bf16_master")


def test_runtime_rejects_unknown_precision_and_cuda_without_bf16(monkeypatch):
    import core.runtime as runtime
    with pytest.raises(ValueError, match="precision must be one of"):
        runtime.Runtime.resolve("cpu", precision="fp8")
    monkeypatch.setattr(runtime, "_available_backends", lambda requested: (True, False))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(SystemExit, match="bfloat16"):
        runtime.Runtime.resolve("auto", precision="bf16_master")
    assert runtime.Runtime.resolve("auto", allow_float16=True).dtype == "float16"    # autocast: as before


# ---------- the pre-training loop ----------

def _write_bins(directory, n=6000):
    """Learnable token files: a repeating pattern of 48 tokens with a little noise."""
    rng = np.random.default_rng(0)
    tokens = (np.arange(n) % 48 + (rng.random(n) < 0.05) * rng.integers(0, 48, n)) % 48
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        tokens.astype(np.uint16).tofile(directory / f"{split}.bin")
    return directory


def _pre_trainer(tmp_path, precision, max_iters=40, eval_iters=20, name="run"):
    from core.config import TrainingConfig
    from core.runtime import Runtime
    from training import MemmapBatcher, PreTrainer, TrainingCheckpoint
    cfg = TrainingConfig(learning_rate=1e-3, max_iters=max_iters, warmup_steps=4, min_lr=1e-4, eval_iters=eval_iters,
                         batch_size=2, block_size=16, gradient_accumulation_steps=2, logger="local",
                         precision=precision)
    out = tmp_path / name
    out.mkdir(exist_ok=True)
    return PreTrainer.from_config(
        cfg, PRETRAIN_MODEL, Runtime.resolve("cpu", precision=precision),
        checkpoint=TrainingCheckpoint(out / "training_state.pt"), best_model_path=str(out / "best.pt"),
        batcher=MemmapBatcher(16, 2, data_dir=str(_write_bins(tmp_path / "bins"))), log_path=str(out / "log.jsonl"))


def _batch_losses(trainer):
    lines = [json.loads(line) for line in trainer.log_path.read_text().splitlines()]
    return np.array([r["batch_loss"] for r in lines if "batch_loss" in r]) * trainer.config.gradient_accumulation_steps


def test_bf16_master_pre_training_tracks_autocast(tmp_path):
    # Not identical: the bf16 run stores its weights rounded to bf16 and computes activations and gradients
    # in bf16 (8 significant bits, ~0.4% relative error per value); the autocast run on the CPU is all fp32.
    # Measured: the 40 losses differ by at most 0.035 (loss ~4.4 -> ~3.4); the bound is about 3x that.
    runs = {}
    for precision in ("autocast", "bf16_master"):
        trainer = _pre_trainer(tmp_path, precision, name=precision)
        trainer.train()
        runs[precision] = _batch_losses(trainer)
    reference, master = runs["autocast"], runs["bf16_master"]
    assert len(reference) == len(master) == 40
    assert master[-5:].mean() < reference[:5].mean() - 0.5     # it learns
    assert np.abs(master - reference).max() < 0.1              # and follows the fp32 run closely


def test_bf16_master_pre_training_saves_bf16_weights_that_every_loader_reads(tmp_path):
    from alignment.models.checkpoints import load_pretrained
    from analysis.checkpoints import load_checkpoint
    from architecture.gemma3 import Gemma3Model
    trainer = _pre_trainer(tmp_path, "bf16_master", max_iters=8, eval_iters=4)
    trainer.train()
    assert trainer.model.tok_emb.weight.dtype == torch.bfloat16
    saved = torch.load(trainer.best_model_path, weights_only=True)
    assert saved["tok_emb.weight"].dtype == torch.bfloat16
    cfg_path = tmp_path / "model_config.json"
    cfg_path.write_text(json.dumps(PRETRAIN_MODEL))
    model, _ = load_pretrained(trainer.best_model_path, cfg_path)                    # SFT init
    assert model.tok_emb.weight.dtype == torch.float32
    assert torch.equal(model.tok_emb.weight, saved["tok_emb.weight"].float())
    loaded = load_checkpoint(trainer.best_model_path, cfg_path)                      # sample.py, evaluate_checkpoint.py
    assert loaded.kind == "state_dict" and next(loaded.model.parameters()).dtype == torch.float32
    notebook = Gemma3Model({**PRETRAIN_MODEL, "dtype": torch.bfloat16})   # 03_inference.ipynb
    notebook.load_state_dict(torch.load(trainer.best_model_path, map_location="cpu"))
    state = torch.load(trainer.checkpoint.path, weights_only=False)
    assert set(state["optimizer"]) == {"inner", "master_weights"}


def test_bf16_master_pre_training_resumes_exactly(tmp_path):
    straight = _pre_trainer(tmp_path, "bf16_master", max_iters=12, eval_iters=4, name="straight")
    straight.train()

    crashed = _pre_trainer(tmp_path, "bf16_master", max_iters=12, eval_iters=4, name="crash")
    micro_step = crashed._micro_step

    def crash_after_nine(epoch, run):
        if epoch == 10:          # the state was saved after the update at micro-batch 9
            raise KeyboardInterrupt
        micro_step(epoch, run)

    crashed._micro_step = crash_after_nine
    with pytest.raises(KeyboardInterrupt):
        crashed.train()
    resumed = _pre_trainer(tmp_path, "bf16_master", max_iters=12, eval_iters=4, name="crash")
    resumed.train()
    assert resumed.start_iter == 10
    for a, b in zip(straight.optimizer.master_weights, resumed.optimizer.master_weights, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(straight.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(a, b)


def test_bf16_pure_pre_training_runs_with_bf16_adam_states(tmp_path):
    trainer = _pre_trainer(tmp_path, "bf16_pure", max_iters=4, eval_iters=10)
    trainer.train()
    assert type(trainer.optimizer) is torch.optim.AdamW
    state = trainer.optimizer.state[trainer.model.tok_emb.weight]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16


# ---------- bf16 checkpoints from the alignment stages load everywhere ----------

def test_bf16_lm_and_reward_checkpoints_load_into_float32_models(tmp_path):
    from alignment.models.checkpoints import load_lm, load_reward_model, save_lm, save_reward_model
    from alignment.models.reward_model import RewardModel
    from analysis.checkpoints import load_checkpoint
    lm = tiny_model().to(torch.bfloat16)
    save_lm(tmp_path / "lm.pt", lm, TINY_CONFIG)
    model, _, _ = load_lm(tmp_path / "lm.pt")
    assert model.tok_emb.weight.dtype == torch.float32
    assert torch.equal(model.tok_emb.weight, lm.tok_emb.weight.float())
    save_reward_model(tmp_path / "rm.pt", RewardModel(tiny_model(1).to(torch.bfloat16)), TINY_CONFIG)
    assert load_reward_model(tmp_path / "rm.pt").backbone.tok_emb.weight.dtype == torch.float32
    for name in ("lm.pt", "rm.pt"):
        assert next(load_checkpoint(tmp_path / name).model.parameters()).dtype == torch.float32
