"""End to end on the CPU: tiny random Gemma 3 -> SFT -> reward model -> PPO -> GRPO -> evaluation.

Runs the real scripts (04-08) as a user would, on a small Instruct fixture written here (no download).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from alignment_fixtures import TINY_CONFIG, tiny_model

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Tom", "Lily", "Ben", "Mia", "Sam"]
THINGS = ["ball", "kite", "cat", "boat", "cake", "tree"]


def _record(i, rng):
    name, a, b = rng.choice(NAMES), rng.choice(THINGS), rng.choice(THINGS)
    story = (f"{name} had a {a}. {name} liked the {a} very much.\n"
             f"One day {name} saw a {b}. \"Look!\" {name} said. They played all day. {name} was happy.")
    return (f"Features: Dialogue\nWords: {a}, {b}, happy\nSummary: {name} plays with a {a}.\n"
            f"Story: \n{story}\n<|endoftext|>\n")


def _write_fixture(path, n, seed):
    rng = random.Random(seed)
    path.write_text("".join(_record(i, rng) for i in range(n)))


def _stage_config(tmp, name, **overrides):
    cfg = json.loads((ROOT / "config" / f"{name}_config.json").read_text())
    cfg.update(logger="local", log_path=str(tmp / f"{name}_log.jsonl"), **overrides)
    path = tmp / f"{name}_config.json"
    path.write_text(json.dumps(cfg))
    return path


def _run(script, *args):
    cmd = [sys.executable, script, "--device", "cpu", *map(str, args)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"{script} failed:\n{result.stdout}\n{result.stderr}"
    assert "[runtime] device=cpu" in result.stdout
    return result.stdout


@pytest.mark.slow
def test_full_alignment_pipeline_on_cpu(tmp_path):
    train, valid = tmp_path / "train.txt", tmp_path / "valid.txt"
    _write_fixture(train, 60, seed=0)
    _write_fixture(valid, 12, seed=1)
    model_cfg = tmp_path / "model_config.json"
    model_cfg.write_text(json.dumps(TINY_CONFIG))
    pretrained = tmp_path / "best_model_params.pt"
    torch.save(tiny_model().state_dict(), pretrained)
    sft, rm = tmp_path / "sft_model.pt", tmp_path / "reward_model.pt"
    ppo, grpo = tmp_path / "ppo_policy.pt", tmp_path / "grpo_policy.pt"
    data = ["--train_file", train, "--valid_file", valid]

    out = _run("04_sft.py", "--config", _stage_config(tmp_path, "sft", batch_size=4, eval_interval=2),
               "--model_config", model_cfg, "--init", pretrained, "--out", sft, *data, "--max_steps", 5, "--limit", 20)
    assert "eval loss" in out and sft.exists()
    assert set(torch.load(sft, weights_only=False)) >= {"model", "model_config", "eval_loss"}

    reward_cfg = _stage_config(tmp_path, "reward", batch_size=2, eval_interval=5, train_skip=0)
    out = _run("05_reward_model.py", "--config", reward_cfg,
               "--sft", sft, "--out", rm, *data, "--max_steps", 5, "--limit", 20)
    assert "accuracy" in out and rm.exists()

    rl = dict(max_new_tokens=12, save_every=1, prompt_skip=0)   # the fixture is tiny: no disjoint slices
    out = _run("06_ppo.py", "--config", _stage_config(tmp_path, "ppo", batch_size=2, **rl),
               "--sft", sft, "--reward_model", rm, "--out", ppo, "--train_file", train, "--max_steps", 2, "--limit", 6)
    assert "kl" in out and "reward" in out and ppo.exists()

    out = _run("07_grpo.py", "--config", _stage_config(tmp_path, "grpo", prompts_per_step=2, group_size=2, **rl),
               "--sft", sft, "--reward_model", rm, "--out", grpo, "--train_file", train, "--max_steps", 2, "--limit", 6)
    assert "reward" in out and grpo.exists()

    results = tmp_path / "eval_results.json"
    out = _run("08_evaluate.py", "--config", _stage_config(tmp_path, "eval", max_new_tokens=12, num_samples_to_print=2),
               "--sft", sft, "--ppo", ppo, "--grpo", grpo, "--reward_model", rm, "--valid_file", valid,
               "--limit", 2, "--out", results)
    summary = json.loads(results.read_text())
    assert set(summary["models"]) == {"sft", "ppo", "grpo"}
    for row in summary["models"].values():
        assert {"rm_score", "word_coverage", "eos_rate", "mean_length", "distinct_1", "distinct_2"} <= set(row)
    assert "word_coverage" in out
