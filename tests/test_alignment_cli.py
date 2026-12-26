"""Shared command-line arguments of scripts 04-08 and the BaseTrainer helpers."""
import argparse
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _defaults(stage):
    from alignment.cli import parse_stage_args
    return vars(parse_stage_args(stage, "test", []))


def test_every_stage_shares_the_common_flags():
    for stage in ("sft", "reward", "ppo", "grpo", "eval"):
        args = _defaults(stage)
        assert args["config"] == f"config/{stage}_config.json"
        assert args["model_config"] == "config/model_config.json"
        assert args["device"] == "auto" and args["limit"] is None
        assert ("max_steps" in args) == (stage != "eval")


def test_stage_paths_default_to_data_models():
    assert _defaults("sft")["init"] == "data/models/best_model_params.pt"
    assert _defaults("sft")["out"] == "data/models/sft_model.pt"
    assert _defaults("reward")["sft"] == "data/models/sft_model.pt"
    assert _defaults("reward")["out"] == "data/models/reward_model.pt"
    assert _defaults("ppo")["out"] == "data/models/ppo_policy.pt"
    assert _defaults("grpo")["out"] == "data/models/grpo_policy.pt"
    assert _defaults("grpo")["reward_model"] == "data/models/reward_model.pt"
    ev = _defaults("eval")
    assert (ev["sft"], ev["ppo"], ev["grpo"], ev["out"]) == (
        "data/models/sft_model.pt", "data/models/ppo_policy.pt", "data/models/grpo_policy.pt", None)


def test_device_choices_are_validated():
    from alignment.cli import parse_stage_args
    with pytest.raises(SystemExit):
        parse_stage_args("ppo", "test", ["--device", "tpu"])


def test_script_help_runs_from_the_repo_root():
    result = subprocess.run([sys.executable, "06_ppo.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and "--reward_model" in result.stdout and "--max_steps" in result.stdout


class _Stage:
    """A BaseTrainer subclass that only records what the loop does."""

    @staticmethod
    def make(cfg, max_steps=None):
        from alignment.trainers.base import BaseTrainer
        from core.runtime import Runtime

        class Recorder(BaseTrainer):
            project = "test"
            print_every = 2
            evaluates = "eval_interval" in cfg
            saves_periodically = "save_every" in cfg

            def total_steps(self):
                return self.capped_steps(5, 10, "items")

            def setup_optimization(self, total_steps):
                self.events = [("setup", total_steps)]

            def train_step(self, step, batch):
                self.events.append(("step", step))
                return {"x": step}, f"x {step}"

            def evaluate_during_training(self, step, run):
                self.events.append(("eval", step))

            def save_checkpoint(self, step):
                self.events.append(("save", step))

        return Recorder(argparse.Namespace(max_steps=max_steps), {"batch_size": 2, **cfg}, Runtime("cpu", "float32"))


class _Run:
    def __init__(self):
        self.logged = []

    def log(self, metrics, step):
        self.logged.append((step, metrics))


def test_base_loop_logs_every_step_and_runs_hooks_at_their_intervals(capsys):
    trainer = _Stage.make({"eval_interval": 2, "save_every": 3}, max_steps=4)
    run = _Run()
    trainer.train(run)
    assert [s for s, _ in run.logged] == [1, 2, 3, 4]
    assert ("eval", 2) in trainer.events and ("eval", 4) in trainer.events and ("eval", 3) not in trainer.events
    assert [e for e in trainer.events if e[0] == "save"] == [("save", 3), ("save", 4)]   # interval and last step
    assert capsys.readouterr().out.splitlines() == ["step 1/4 | x 1", "step 2/4 | x 2", "step 4/4 | x 4"]


def test_base_loop_skips_hooks_the_stage_does_not_use():
    trainer = _Stage.make({})
    trainer.train(_Run())
    assert {e[0] for e in trainer.events} == {"setup", "step"}


def test_a_stage_hook_without_its_config_key_fails_at_the_first_step():
    trainer = _Stage.make({"eval_interval": 2})
    del trainer.cfg["eval_interval"]
    with pytest.raises(KeyError, match="eval_interval"):
        trainer.train(_Run())


def test_capped_steps_needs_one_full_batch():
    trainer = _Stage.make({}, max_steps=0)
    with pytest.raises(SystemExit, match="batch_size=2 items, got 10"):
        trainer.total_steps()
