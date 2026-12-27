"""The size presets in config/sizes/ and the tutorial chain built on them (tutorial/code/chain.py)."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("tiny", "small", "full")
STAGE_FILES = ("sft", "reward", "ppo", "grpo", "eval")
STAGE_DIRS = {"sft": "sft", "reward": "reward_model", "ppo": "ppo", "grpo": "grpo", "eval": "eval"}


def _json(path):
    return json.loads(Path(path).read_text())


@pytest.mark.parametrize("size", SIZES)
def test_each_preset_is_a_complete_documented_set(size):
    names = sorted(p.name for p in (ROOT / "config" / "sizes" / size).glob("*.json"))
    assert names == sorted([f"{s}_config.json" for s in STAGE_FILES] + ["model_config.json", "training_config.json"])
    assert all(_json(ROOT / "config" / "sizes" / size / n)["_notes"] for n in names)


@pytest.mark.parametrize("size", SIZES)
def test_stage_configs_have_the_shipped_keys_and_write_under_runs(size):
    for stem in STAGE_FILES:
        shipped = _json(ROOT / f"config/{stem}_config.json")
        preset = _json(ROOT / f"config/sizes/{size}/{stem}_config.json")
        assert set(preset) == set(shipped)
        path = preset["out"] if stem == "eval" else preset["log_path"]
        assert path.startswith(f"runs/tutorial/{size}/{STAGE_DIRS[stem]}/")
        if size == "full":
            changed = {k for k in shipped if k != "_notes" and shipped[k] != preset[k]}
            assert changed == ({"out"} if stem == "eval" else {"log_path"})


@pytest.mark.parametrize("size", SIZES)
def test_training_and_model_configs_load(size):
    from architecture import Gemma3Model, load_model_config
    from core.config import TrainingConfig
    config = TrainingConfig.from_json(ROOT / f"config/sizes/{size}/training_config.json")
    model_config = load_model_config(ROOT / f"config/sizes/{size}/model_config.json", dtype=torch.float32)
    assert config.block_size <= model_config["context_length"]
    assert len(model_config["layer_types"]) == model_config["n_layers"]
    with torch.device("meta"):
        Gemma3Model(model_config)


def test_full_preset_equals_the_shipped_model_and_training_configs():
    for name in ("model_config", "training_config"):
        preset = {k: v for k, v in _json(ROOT / f"config/sizes/full/{name}.json").items() if k != "_notes"}
        assert preset == _json(ROOT / f"config/{name}.json")


def test_small_preset_shape_and_token_budget():
    model = _json(ROOT / "config/sizes/small/model_config.json")
    assert (model["n_layers"], model["emb_dim"], model["head_dim"], model["hidden_dim"]) == (6, 256, 64, 768)
    assert model["layer_types"] == ["sliding_attention"] * 5 + ["full_attention"]
    t = _json(ROOT / "config/sizes/small/training_config.json")
    assert t["block_size"] == 512 and 19e6 <= t["max_iters"] * t["batch_size"] * t["block_size"] <= 22e6


@pytest.fixture()
def chain(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tutorial" / "code"))
    import chain as module
    yield module
    sys.modules.pop("chain", None)


@pytest.mark.parametrize("size", SIZES)
def test_every_stage_reads_what_the_previous_stage_wrote(chain, size):
    commands = {stage: chain.stage_args(size, stage) for stage in chain.STAGES}
    for args in commands.values():
        for value in args[1:]:
            if value.startswith("config/"):
                assert (ROOT / value).exists(), value
    outputs = {"pretrain": f"runs/tutorial/{size}/pretrain/best_model_params.pt"}
    for stage, flag in (("sft", "--out"), ("reward_model", "--out"), ("ppo", "--out"), ("grpo", "--out")):
        outputs[stage] = commands[stage][commands[stage].index(flag) + 1]
    assert commands["sft"][commands["sft"].index("--init") + 1] == outputs["pretrain"]
    assert commands["reward_model"][commands["reward_model"].index("--sft") + 1] == outputs["sft"]
    for stage in ("ppo", "grpo", "eval"):
        assert commands[stage][commands[stage].index("--reward_model") + 1] == outputs["reward_model"]
    assert commands["eval"][commands["eval"].index("--grpo") + 1] == outputs["grpo"]
    assert chain.stages_upto("grpo") == ["pretrain", "sft", "reward_model", "grpo"]
