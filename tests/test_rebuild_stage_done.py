"""``rebuild.stage_done``: a stage is skipped only when it finished, so a half-done run is run again."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tutorial" / "code"))
import rebuild  # noqa: E402
import tutorial_lib  # noqa: E402

PRESET = "zz_stage_done_test"


@pytest.fixture
def preset(monkeypatch, tmp_path):
    """A preset folder and run folder in a temporary repository layout.

    Args:
        monkeypatch: The pytest fixture.
        tmp_path: The pytest fixture.

    Returns:
        The run folder of the preset.
    """
    monkeypatch.chdir(tmp_path)
    configs = Path("config/sizes") / PRESET
    configs.mkdir(parents=True)
    for name in ("training_config", "ppo_config", "grpo_config"):
        (configs / f"{name}.json").write_text(json.dumps({"max_iters": 50, "max_steps": 20}))
    runs = tutorial_lib.RUNS / PRESET
    for stage in tutorial_lib.STAGES:
        (runs / stage).mkdir(parents=True)
    return runs


def _save(path: Path, **payload) -> None:
    """Writes a stand-in checkpoint.

    Args:
        path: Where to write it.
        **payload: Its contents.
    """
    torch.save(payload, path)


def test_missing_output_is_not_done(preset):
    assert not any(rebuild.stage_done(PRESET, stage) for stage in tutorial_lib.STAGES)


@pytest.mark.parametrize("stage,file", [("ppo", "ppo_policy.pt"), ("grpo", "grpo_policy.pt")])
def test_rl_stage_done_only_at_max_steps(preset, stage, file):
    _save(preset / stage / file, step=10)                    # a periodic save half-way through
    assert not rebuild.stage_done(PRESET, stage)
    _save(preset / stage / file, step=20)                    # the save at the last step
    assert rebuild.stage_done(PRESET, stage)


def test_pretrain_done_only_at_last_micro_batch(preset):
    (preset / "pretrain" / "best_model_params.pt").write_bytes(b"x")
    assert not rebuild.stage_done(PRESET, "pretrain")        # no training state yet
    _save(preset / "pretrain" / "training_state.pt", epoch=24)
    assert not rebuild.stage_done(PRESET, "pretrain")
    _save(preset / "pretrain" / "training_state.pt", epoch=49)
    assert rebuild.stage_done(PRESET, "pretrain")


def test_other_stages_done_when_output_exists(preset):
    (preset / "sft" / "sft_model.pt").write_bytes(b"x")
    assert rebuild.stage_done(PRESET, "sft")
