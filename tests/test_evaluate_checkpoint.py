"""evaluate_checkpoint.py: seeded train / validation loss and perplexity of any language model."""
import json
import math

import pytest
import torch
from analysis_fixtures import load_script, write_checkpoints, write_model_config, write_token_files


def test_evaluate_loss_matches_the_pretraining_estimator(tmp_path):
    from alignment_fixtures import tiny_model
    from analysis.perplexity import evaluate_loss
    from core.runtime import Runtime
    from training.batching import MemmapBatcher
    from training.loss import LossEstimator
    data_dir = write_token_files(tmp_path / "data")
    runtime = Runtime.resolve("cpu")
    model = tiny_model()
    report = evaluate_loss(model, runtime, batches=3, batch_size=2, block_size=16, data_dir=data_dir, seed=7)
    assert not model.training                         # left in eval mode
    torch.manual_seed(7)
    expected = LossEstimator(MemmapBatcher(16, 2, data_dir=str(data_dir)), 3, runtime).estimate_loss(model)
    assert report.val_loss == pytest.approx(float(expected["val"]))
    assert report.train_loss == pytest.approx(float(expected["train"]))
    assert report.val_perplexity == pytest.approx(math.exp(report.val_loss))
    again = evaluate_loss(model, runtime, batches=3, batch_size=2, block_size=16, data_dir=data_dir, seed=7)
    assert again == report


def test_evaluate_loss_validates_its_inputs(tmp_path):
    from alignment_fixtures import TINY_CONFIG, tiny_model
    from analysis.perplexity import evaluate_loss
    from core.runtime import Runtime
    runtime, model = Runtime.resolve("cpu"), tiny_model()
    with pytest.raises(SystemExit, match="validation.bin"):
        evaluate_loss(model, runtime, batches=1, batch_size=1, block_size=8, data_dir=tmp_path, seed=0)
    data_dir = write_token_files(tmp_path / "data")
    with pytest.raises(SystemExit, match="context_length"):
        evaluate_loss(model, runtime, 1, 1, TINY_CONFIG["context_length"] + 1, data_dir, 0)
    with pytest.raises(SystemExit, match="batches"):
        evaluate_loss(model, runtime, 0, 1, 8, data_dir, 0)


@pytest.mark.parametrize("name", ["pretrained", "sft"])
def test_evaluate_script_prints_and_writes_json(tmp_path, capsys, name):
    _, paths = write_checkpoints(tmp_path)
    data_dir = write_token_files(tmp_path / "data")
    script = load_script("evaluate_checkpoint.py")
    out_json = tmp_path / "eval.json"
    script.main(["--checkpoint", str(paths[name]), "--model_config", str(write_model_config(tmp_path)),
                 "--device", "cpu", "--batches", "2", "--batch_size", "2", "--block_size", "16",
                 "--data_dir", str(data_dir), "--out", str(out_json)])
    printed = capsys.readouterr().out
    result = json.loads(out_json.read_text())
    assert result["checkpoint"] == str(paths[name]) and result["batches"] == 2
    assert f"val   loss {result['val_loss']:.4f}" in printed and "perplexity" in printed
    assert math.isfinite(result["val_perplexity"])
