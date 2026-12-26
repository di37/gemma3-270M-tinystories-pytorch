"""Tests for the bug fixes to the baseline (see FIXES.md)."""
import json
import math

import pytest
import torch


# ---------- 1. device + precision: Apple GPU, bf16 autocast, fp32 master weights ----------

def test_device_prefers_cuda_then_mps_then_cpu():
    from core.runtime import select_device_and_dtype as r
    assert r("cuda", "bfloat16", cuda=True, cuda_bf16=True, mps=False) == ("cuda", "bfloat16")
    assert r("cuda", "bfloat16", cuda=True, cuda_bf16=False, mps=False) == ("cuda", "float16")
    assert r("cuda", "bfloat16", cuda=False, cuda_bf16=False, mps=True) == ("mps", "bfloat16")
    assert r("cuda", "bfloat16", cuda=False, cuda_bf16=False, mps=False) == ("cpu", "float32")


def test_master_weights_are_fp32():
    from core.config import TrainingConfig
    assert TrainingConfig.from_json("config/training_config.json").param_dtype == torch.float32


def test_fp32_master_weights_let_embeddings_learn():
    # The baseline built the model in bf16: AdamW steps of ~1e-4 on weights near 1.0 round away.
    from architecture import Gemma3Model, load_model_config
    from core.config import TrainingConfig
    param_dtype = TrainingConfig.from_json("config/training_config.json").param_dtype
    cfg = {**load_model_config(), "dtype": param_dtype, "n_layers": 2,
           "layer_types": ["sliding_attention", "full_attention"], "vocab_size": 64, "context_length": 64}
    torch.manual_seed(0)
    model = Gemma3Model(cfg)
    before = model.tok_emb.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 64, (2, 16))
    for _ in range(3):
        _, loss = model(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad()
    moved = (model.tok_emb.weight - before)[x.unique()].abs()
    assert model.tok_emb.weight.dtype == torch.float32
    assert (moved > 0).float().mean() > 0.99


# ---------- 2. learning-rate schedule ----------

def _lrs(**kw):
    from training.lr_schedule import build_lr_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=kw["learning_rate"])
    sched, n_updates = build_lr_scheduler(opt, **kw)
    lrs = []
    for _ in range(n_updates):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs, n_updates


def test_schedule_counts_optimizer_updates_not_micro_batches():
    lrs, n = _lrs(learning_rate=1e-4, min_lr=1e-5, warmup_steps=1000, max_iters=150_000, gradient_accumulation_steps=32)
    assert n == math.ceil(150_000 / 32)


def test_schedule_warms_up_then_decays_to_min_lr():
    lrs, n = _lrs(learning_rate=1e-4, min_lr=1e-5, warmup_steps=1000, max_iters=150_000, gradient_accumulation_steps=32)
    peak = max(lrs)
    assert peak == pytest.approx(1e-4, rel=1e-3)
    i = lrs.index(peak)
    assert all(a <= b + 1e-12 for a, b in zip(lrs[:i], lrs[1:i + 1], strict=True))        # rises during warmup
    assert all(a >= b - 1e-12 for a, b in zip(lrs[i:-1], lrs[i + 1:], strict=True))         # never rises afterwards
    assert lrs[-1] == pytest.approx(1e-5, rel=0.05)


def test_min_lr_above_learning_rate_is_rejected():
    with pytest.raises(ValueError, match="min_lr"):
        _lrs(learning_rate=1e-4, min_lr=5e-4, warmup_steps=1000, max_iters=150_000, gradient_accumulation_steps=32)


def test_shipped_config_has_a_decaying_schedule():
    cfg = json.load(open("config/training_config.json"))
    assert cfg["min_lr"] < cfg["learning_rate"]


# ---------- 3. end-of-text between stories ----------

def test_gpt2_processor_appends_end_of_text():
    from data_processor import processor_gpt2_tokenizer
    out = processor_gpt2_tokenizer({"text": "Once upon a time."})
    assert out["ids"][-1] == 50256 and out["len"] == len(out["ids"])
    assert 50256 not in out["ids"][:-1]


# ---------- 4. optional W&B ----------

def test_local_logger_writes_jsonl(tmp_path):
    from core.run_logger import RunLogger
    log = RunLogger(backend="local", log_path=tmp_path / "log.jsonl", config={"lr": 1e-4})
    with log:
        log.log({"train_loss": 2.5}, step=10)
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert lines[0]["config"] == {"lr": 1e-4}
    assert lines[1] == {"step": 10, "train_loss": 2.5}


def test_auto_backend_is_local_without_wandb_credentials(monkeypatch, tmp_path):
    from core import run_logger
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(run_logger, "_netrc_has_wandb", lambda: False)
    assert run_logger.choose_backend("auto") == "local"


def test_auto_backend_is_wandb_with_api_key(monkeypatch):
    from core import run_logger
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    assert run_logger.choose_backend("auto") == "wandb"
