"""02_pre_training.py's optional flags (--training_config, --model_config, --out_dir, --data_dir, --device)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from alignment_fixtures import TINY_CONFIG

ROOT = Path(__file__).resolve().parents[1]
TRAINING = {"learning_rate": 1e-3, "max_iters": 8, "warmup_steps": 2, "min_lr": 1e-4, "eval_iters": 4,
            "batch_size": 2, "block_size": 16, "gradient_accumulation_steps": 2, "logger": "local"}


def _script():
    spec = importlib.util.spec_from_file_location("pre_training_script", ROOT / "02_pre_training.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["pre_training_script"] = module
    spec.loader.exec_module(module)
    return module


def _write_bins(directory, n=4000):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "validation"):
        rng.integers(0, 50257, n, dtype=np.uint16).tofile(directory / f"{split}.bin")
    return directory


def test_defaults_are_the_paths_the_script_always_used():
    args = vars(_script().build_parser().parse_args([]))
    assert args == {"training_config": "config/training_config.json", "model_config": "config/model_config.json",
                    "out_dir": "data/models", "data_dir": "data/processed_datasets", "device": "auto"}


def test_from_dirs_with_defaults_matches_the_constructor_defaults():
    from core.config import TrainingConfig
    from core.runtime import Runtime
    from training import BEST_MODEL_PATH, TRAINING_STATE_PATH, PreTrainer
    from training.pre_trainer import TRAIN_LOG_PATH
    cfg = TrainingConfig(**TRAINING)
    model_cfg = {**TINY_CONFIG, "context_length": 32}
    via_dirs = PreTrainer.from_dirs(cfg, model_cfg, Runtime("cpu", "float32"))
    plain = PreTrainer.from_config(cfg, model_cfg, Runtime("cpu", "float32"))
    for trainer in (via_dirs, plain):
        assert trainer.best_model_path == Path(BEST_MODEL_PATH) and trainer.log_path == Path(TRAIN_LOG_PATH)
        assert trainer.checkpoint.path == Path(TRAINING_STATE_PATH)
    assert via_dirs.batcher == plain.batcher


def test_flags_move_every_file_and_the_run_resumes_there(tmp_path, capsys):
    training, model = tmp_path / "training.json", tmp_path / "model.json"
    training.write_text(json.dumps({"_notes": ["dropped"], **TRAINING}))
    model.write_text(json.dumps({**TINY_CONFIG, "context_length": 32, "dtype": "float32"}))
    out = tmp_path / "runs" / "new" / "pretrain"                   # does not exist yet
    argv = ["--training_config", str(training), "--model_config", str(model), "--out_dir", str(out),
            "--data_dir", str(_write_bins(tmp_path / "bins")), "--device", "cpu"]
    _script().main(argv)
    assert sorted(p.name for p in out.iterdir()) == ["best_model_params.pt", "train_log.jsonl", "training_state.pt"]
    assert f"logging to {out / 'train_log.jsonl'}" in capsys.readouterr().out
    _script().main(argv)
    assert "already finished all 8 micro-batches" in capsys.readouterr().out
