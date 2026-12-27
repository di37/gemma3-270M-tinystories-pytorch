"""Every alignment stage trains in ``"precision": "bf16_master"`` and its checkpoint feeds the next stage."""
import json
import random

import pytest
import torch

from alignment_fixtures import TINY_CONFIG, tiny_model

NAMES = ["Tom", "Lily", "Ben", "Mia"]
THINGS = ["ball", "kite", "cat", "boat", "cake"]


def _write_records(path, n, seed):
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        name, a, b = rng.choice(NAMES), rng.choice(THINGS), rng.choice(THINGS)
        records.append(f"Features: Dialogue\nWords: {a}, {b}\nSummary: {name} plays.\n"
                       f"Story: \n{name} had a {a}. One day {name} saw a {b}. {name} was happy.\n<|endoftext|>\n")
    path.write_text("".join(records))


def _stage_config(tmp_path, stage, precision, **overrides):
    cfg = json.loads(open(f"config/{stage}_config.json").read())
    cfg.update(logger="local", log_path=str(tmp_path / f"{stage}_log.jsonl"), precision=precision, **overrides)
    path = tmp_path / f"{stage}_{precision}.json"
    path.write_text(json.dumps(cfg))
    return str(path)


def _trainer(stage, argv):
    from alignment.cli import parse_stage_args
    from alignment.trainers.grpo import GRPOTrainer
    from alignment.trainers.ppo import PPOTrainer
    from alignment.trainers.reward import RewardModelTrainer
    from alignment.trainers.sft import SFTTrainer
    cls = {"sft": SFTTrainer, "reward": RewardModelTrainer, "ppo": PPOTrainer, "grpo": GRPOTrainer}[stage]
    return cls.from_args(parse_stage_args(stage, "test", ["--device", "cpu", "--max_steps", "1", *map(str, argv)]))


@pytest.fixture()
def files(tmp_path):
    train, valid = tmp_path / "train.txt", tmp_path / "valid.txt"
    _write_records(train, 40, seed=0)
    _write_records(valid, 8, seed=1)
    model_cfg = tmp_path / "model_config.json"
    model_cfg.write_text(json.dumps(TINY_CONFIG))
    init = tmp_path / "best_model_params.pt"     # as bf16 pre-training writes it
    torch.save({k: v.to(torch.bfloat16) for k, v in tiny_model().state_dict().items()}, init)
    return {"train": train, "valid": valid, "model_config": model_cfg, "init": init, "dir": tmp_path}


def _lm_params_are_bf16(lm):
    return lm.tok_emb.weight.dtype == lm.out_head.weight.dtype == torch.bfloat16


def _saved_dtype(path, key="model"):
    return torch.load(path, weights_only=True)[key]["tok_emb.weight"].dtype


def test_every_stage_trains_one_step_in_bf16_master(files):
    from core.master_weights import MasterWeightOptimizer
    d, data = files["dir"], ["--train_file", files["train"], "--valid_file", files["valid"]]
    sft, rm, ppo, grpo = d / "sft.pt", d / "rm.pt", d / "ppo.pt", d / "grpo.pt"

    trainer = _trainer("sft", ["--config", _stage_config(d, "sft", "bf16_master", batch_size=4, eval_interval=1),
                               "--model_config", files["model_config"], "--init", files["init"], "--out", sft, *data])
    before = trainer.model.tok_emb.weight.detach().clone()
    trainer.fit()
    assert isinstance(trainer.optimizer, MasterWeightOptimizer) and _lm_params_are_bf16(trainer.model)
    assert not torch.equal(before, trainer.model.tok_emb.weight) and _saved_dtype(sft) == torch.bfloat16

    trainer = _trainer("reward", ["--config", _stage_config(d, "reward", "bf16_master", batch_size=2, eval_interval=1,
                                                            train_skip=0), "--sft", sft, "--out", rm, *data])
    trainer.fit()
    assert isinstance(trainer.optimizer, MasterWeightOptimizer) and _lm_params_are_bf16(trainer.model.backbone)
    assert trainer.model.head.weight.dtype == torch.float32               # small heads stay fp32
    assert _saved_dtype(rm, "backbone") == torch.bfloat16

    rl = dict(max_new_tokens=8, save_every=1, prompt_skip=0)
    rl_args = ["--sft", sft, "--reward_model", rm, "--train_file", files["train"], "--limit", 6]
    trainer = _trainer("ppo", ["--config", _stage_config(d, "ppo", "bf16_master", batch_size=2, **rl),
                               "--out", ppo, *rl_args])
    trainer.fit()
    assert isinstance(trainer.optimizer, MasterWeightOptimizer) and _lm_params_are_bf16(trainer.policy.lm)
    assert trainer.policy.value_head.weight.dtype == torch.float32
    assert _lm_params_are_bf16(trainer.models.reference)     # the reference equals the initial (bf16) policy

    trainer = _trainer("grpo", ["--config", _stage_config(d, "grpo", "bf16_master", prompts_per_step=2, group_size=2,
                                                          **rl), "--out", grpo, *rl_args])
    trainer.fit()
    assert isinstance(trainer.optimizer, MasterWeightOptimizer) and _lm_params_are_bf16(trainer.model)
    assert _saved_dtype(ppo) == _saved_dtype(grpo) == torch.bfloat16


def test_autocast_default_keeps_float32_weights_and_a_plain_adamw(files):
    d = files["dir"]
    trainer = _trainer("sft", ["--config", _stage_config(d, "sft", "autocast", batch_size=4, eval_interval=1),
                               "--model_config", files["model_config"], "--init", files["init"], "--out", d / "s.pt",
                               "--train_file", files["train"], "--valid_file", files["valid"]])
    trainer.fit()                                        # a bf16 pre-training file still initialises fp32 SFT
    assert type(trainer.optimizer) is torch.optim.AdamW and trainer.model.tok_emb.weight.dtype == torch.float32
    assert _saved_dtype(d / "s.pt") == torch.float32


def test_bf16_pure_sft_runs_without_a_master_copy(files):
    d = files["dir"]
    trainer = _trainer("sft", ["--config", _stage_config(d, "sft", "bf16_pure", batch_size=4, eval_interval=1),
                               "--model_config", files["model_config"], "--init", files["init"], "--out", d / "p.pt",
                               "--train_file", files["train"], "--valid_file", files["valid"]])
    trainer.fit()
    assert type(trainer.optimizer) is torch.optim.AdamW and _lm_params_are_bf16(trainer.model)


def test_an_invalid_precision_stops_the_stage_before_loading_models(files):
    d = files["dir"]
    with pytest.raises(ValueError, match="precision must be one of"):
        _trainer("sft", ["--config", _stage_config(d, "sft", "fp16"), "--init", d / "missing.pt"])
