"""core/: config loading, Runtime, atomic saves, next-token sampling, and no config reads at import."""
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


# ---------- config ----------

def test_load_json_config_drops_documentation_keys(tmp_path):
    from core.config import load_json_config
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"_notes": ["x"], "lr": 1e-4, "seed": 3}))
    assert load_json_config(path) == {"lr": 1e-4, "seed": 3}


def test_load_json_config_fails_clearly(tmp_path):
    from core.config import load_json_config
    with pytest.raises(SystemExit, match="not found"):
        load_json_config(tmp_path / "missing.json")
    (tmp_path / "list.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        load_json_config(tmp_path / "list.json")


def test_load_model_config_returns_a_fresh_dict_with_optional_dtype():
    from core.config import load_model_config
    a = load_model_config()
    a["emb_dim"] = -1
    b = load_model_config(dtype=torch.float32)
    assert b["emb_dim"] == 640 and b["dtype"] is torch.float32
    assert load_model_config()["dtype"] == "bfloat16"


def test_training_config_reads_the_shipped_file():
    from core.config import TrainingConfig
    cfg = TrainingConfig.from_json("config/training_config.json")
    raw = json.loads(Path("config/training_config.json").read_text())
    assert cfg.max_iters == raw["max_iters"] and cfg.block_size == raw["block_size"]
    assert list(cfg.logged_hyperparameters()) == [
        "learning_rate", "max_iters", "warmup_steps", "min_lr", "eval_iters", "batch_size", "block_size"]
    with pytest.raises(AttributeError):
        cfg.max_iters = 1          # frozen


def test_training_config_rejects_unknown_and_missing_keys(tmp_path):
    from core.config import TrainingConfig
    raw = json.loads(Path("config/training_config.json").read_text())
    (tmp_path / "typo.json").write_text(json.dumps({**raw, "lerning_rate": 1.0}))
    with pytest.raises(ValueError, match="lerning_rate"):
        TrainingConfig.from_json(tmp_path / "typo.json")
    (tmp_path / "short.json").write_text(json.dumps({k: v for k, v in raw.items() if k != "max_iters"}))
    with pytest.raises(ValueError, match="max_iters"):
        TrainingConfig.from_json(tmp_path / "short.json")


def test_importing_the_packages_reads_no_config(tmp_path):
    """Before the refactor, importing architecture/ or training/ opened config/*.json (cwd-relative)."""
    code = "import architecture, training, data_processor, alignment.trainers.ppo, alignment.evaluation.evaluator"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_legacy_model_config_attribute_is_lazy_and_fresh():
    import architecture
    first = architecture.model_config
    first["dtype"] = torch.bfloat16
    assert architecture.model_config["dtype"] == "bfloat16"     # a new dict on every access
    with pytest.raises(AttributeError):
        getattr(architecture, "no_such_name")  # noqa: B009 (the lookup itself is under test)


# ---------- runtime ----------

def test_runtime_resolves_cpu_without_autocast():
    from core.runtime import Runtime
    rt = Runtime.resolve("cpu")
    assert (rt.device, rt.dtype, rt.param_dtype) == ("cpu", "float32", torch.float32)
    assert isinstance(rt.autocast(), nullcontext)
    assert rt.describe() == "[runtime] device=cpu dtype=float32 (weights float32)"
    assert not rt.uses_grad_scaler


def test_runtime_float16_only_where_a_grad_scaler_exists(monkeypatch):
    from core import runtime
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "is_bf16_supported", lambda: False)
    assert runtime.Runtime.resolve("auto", allow_float16=True).dtype == "float16"
    assert runtime.Runtime.resolve("auto", allow_float16=True).uses_grad_scaler
    assert runtime.Runtime.resolve("auto").dtype == "float32"     # alignment: no GradScaler, so no fp16


def test_runtime_device_type_and_gpu_autocast():
    from core.runtime import Runtime
    rt = Runtime(device="cuda:1", dtype="bfloat16")
    assert rt.device_type == "cuda"
    ctx = Runtime(device="mps", dtype="bfloat16").autocast()
    assert isinstance(ctx, torch.autocast) and ctx.fast_dtype == torch.bfloat16
    # "device": "cpu" in training_config.json on a CUDA machine: the CPU never autocasts (as before)
    assert isinstance(Runtime(device="cpu", dtype="bfloat16").autocast(), nullcontext)


def test_runtime_rejects_unavailable_or_unknown_devices(monkeypatch):
    from core import runtime
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="cuda"):
        runtime.Runtime.resolve("cuda")
    with pytest.raises(ValueError, match="device"):
        runtime.Runtime.resolve("tpu")


def test_seed_everything_fixes_python_and_torch():
    import random

    from core.runtime import seed_everything
    seed_everything(7)
    a = (random.random(), torch.rand(1).item())
    seed_everything(7)
    assert (random.random(), torch.rand(1).item()) == a


# ---------- io ----------

def test_atomic_torch_save_creates_parents_and_leaves_no_temporary(tmp_path):
    from core.io import atomic_torch_save
    path = atomic_torch_save({"x": torch.arange(3)}, tmp_path / "a" / "b" / "c.pt")
    assert torch.equal(torch.load(path)["x"], torch.arange(3))
    assert [p.name for p in path.parent.iterdir()] == ["c.pt"]


# ---------- sampling ----------

def test_sample_next_greedy_and_top_k():
    from core.sampling import sample_next
    logits = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 4.9]])
    assert sample_next(logits, temperature=0).tolist() == [1, 0]
    torch.manual_seed(0)
    draws = {tuple(sample_next(logits, temperature=1.0, top_k=2).tolist()) for _ in range(50)}
    assert all(a in (1, 2) and b in (0, 2) for a, b in draws)


def test_logger_rejects_unknown_backend():
    from core.run_logger import choose_backend
    with pytest.raises(ValueError, match="logger"):
        choose_backend("tensorboard")
