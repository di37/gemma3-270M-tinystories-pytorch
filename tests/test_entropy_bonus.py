"""Entropy bonus in PPO and GRPO: off by default (identical numbers), logged and applied when > 0."""
import math
from contextlib import nullcontext

import pytest
import torch

from alignment_fixtures import tiny_model


def test_token_entropy_of_uniform_and_one_hot_distributions():
    from alignment.rl.entropy import masked_entropy, token_entropy
    logits = torch.zeros(1, 3, 8)
    logits[0, 1] = torch.tensor([50.0] + [0.0] * 7)
    ent = token_entropy(logits)
    assert ent.shape == (1, 2)                          # one per predicting position, like token_logprobs
    assert ent[0, 0].item() == pytest.approx(math.log(8))
    assert ent[0, 1].item() == pytest.approx(0.0, abs=1e-5)
    assert masked_entropy(logits, torch.tensor([[1.0, 0.0]])).item() == pytest.approx(math.log(8))


def test_entropy_coef_is_validated():
    from alignment.rl.entropy import entropy_coef
    assert entropy_coef({}) == 0.0
    assert entropy_coef({"entropy_coef": 0.01}) == 0.01
    with pytest.raises(ValueError, match="entropy_coef"):
        entropy_coef({"entropy_coef": -0.1})


def test_grpo_loss_subtracts_the_entropy_bonus_per_response():
    from alignment.rl.grpo import grpo_loss
    logp = torch.zeros(2, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    adv = torch.tensor([1.0, -1.0])
    base, stats = grpo_loss(logp, logp, logp, adv, mask, clip_eps=0.2, kl_coef=0.1)
    entropy = torch.tensor([[1.0, 3.0, 9.0], [2.0, 9.0, 9.0]])
    bonus, stats_e = grpo_loss(logp, logp, logp, adv, mask, clip_eps=0.2, kl_coef=0.1, entropy=entropy,
                               entropy_coef=0.5)
    # per-response mean entropy: 2 and 2 -> mean 2, times 0.5
    assert bonus.item() == pytest.approx(base.item() - 1.0)
    assert "entropy" not in stats and stats_e["entropy"] == pytest.approx(2.0)


def _rollout(model, n=2, t=10):
    from alignment.rl.rollout import sequence_logprobs
    torch.manual_seed(0)
    ids = torch.randint(0, 100, (n, t))
    mask = torch.zeros(n, t - 1)
    mask[:, 4:] = 1.0
    old = sequence_logprobs(model, ids, nullcontext())
    return {"input_ids": ids, "action_mask": mask, "old_logprobs": old, "ref_logprobs": old.clone()}


def _grpo_run(coef):
    from alignment.rl.grpo import grpo_update
    torch.manual_seed(0)
    model = tiny_model()
    rollout = {**_rollout(model), "advantages": torch.tensor([1.0, -1.0])}
    cfg = {"grpo_epochs": 1, "clip_eps": 0.2, "kl_coef": 0.05, "grad_clip": 1.0, "entropy_coef": coef}
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    stats = grpo_update(model, opt, rollout, cfg, nullcontext())
    return stats, model


def test_grpo_update_unchanged_at_zero_and_logs_entropy_when_positive():
    from alignment.rl.grpo import grpo_update
    stats0, m0 = _grpo_run(0.0)
    assert "entropy" not in stats0
    # absent key == 0.0
    torch.manual_seed(0)
    model = tiny_model()
    rollout = {**_rollout(model), "advantages": torch.tensor([1.0, -1.0])}
    grpo_update(model, torch.optim.SGD(model.parameters(), lr=0.1), rollout,
                {"grpo_epochs": 1, "clip_eps": 0.2, "kl_coef": 0.05, "grad_clip": 1.0}, nullcontext())
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), model.parameters(), strict=True))
    stats1, m1 = _grpo_run(1.0)
    assert stats1["entropy"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters(), strict=True))


def test_ppo_update_adds_the_entropy_bonus_only_when_enabled():
    from alignment.models.policy import PolicyWithValue
    from alignment.rl.ppo import ppo_update

    def run(coef):
        torch.manual_seed(0)
        policy = PolicyWithValue(tiny_model())
        rollout = _rollout(policy.lm)
        zeros = torch.zeros_like(rollout["old_logprobs"])
        rollout = {**rollout, "old_values": zeros, "returns": zeros + 1.0, "advantages": zeros + 0.5}
        cfg = {"ppo_epochs": 1, "clip_eps": 0.2, "value_clip": 0.2, "vf_coef": 0.5, "grad_clip": 1.0}
        if coef is not None:
            cfg["entropy_coef"] = coef
        stats = ppo_update(policy, torch.optim.SGD(policy.parameters(), lr=0.1), rollout, cfg, nullcontext())
        return stats, policy

    base, p_base = run(None)
    zero, p_zero = run(0.0)
    assert base == zero and "entropy" not in base
    assert all(torch.equal(a, b) for a, b in zip(p_base.parameters(), p_zero.parameters(), strict=True))
    bonus, p_bonus = run(1.0)
    assert bonus["entropy"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(p_base.parameters(), p_bonus.parameters(), strict=True))


# ---------- trainers ----------

def _rl_trainer(tmp_path, stage, **overrides):
    import argparse
    import json

    from alignment.models.checkpoints import save_lm, save_reward_model
    from alignment.models.reward_model import RewardModel
    from alignment.trainers.grpo import GRPOTrainer
    from alignment.trainers.ppo import PPOTrainer
    from alignment_fixtures import SAMPLE_TEXT, TINY_CONFIG
    from core.runtime import Runtime

    data = tmp_path / "train.txt"
    data.write_text(SAMPLE_TEXT * 2)
    sft, rm = tmp_path / "sft.pt", tmp_path / "rm.pt"
    save_lm(sft, tiny_model(), TINY_CONFIG)
    save_reward_model(rm, RewardModel(tiny_model(1)), TINY_CONFIG)
    cfg = {k: v for k, v in json.loads(open(f"config/{stage}_config.json").read()).items() if not k.startswith("_")}
    cfg.update(max_new_tokens=6, prompt_skip=0, batch_size=2, prompts_per_step=1, group_size=2, **overrides)
    args = argparse.Namespace(sft=str(sft), reward_model=str(rm), out=str(tmp_path / "out.pt"),
                              train_file=str(data), limit=4, max_steps=1, model_config=None)
    trainer_cls = {"ppo": PPOTrainer, "grpo": GRPOTrainer}[stage]
    return trainer_cls(args, cfg, Runtime.resolve("cpu"))


@pytest.mark.parametrize("stage", ["ppo", "grpo"])
def test_rl_trainers_log_entropy_only_when_enabled(tmp_path, stage):
    trainer = _rl_trainer(tmp_path, stage)
    trainer.setup_optimization(1)
    metrics, progress = trainer.train_step(1, None)
    assert "entropy" not in metrics and "entropy" not in progress
    trainer = _rl_trainer(tmp_path, stage, entropy_coef=0.01)
    trainer.setup_optimization(1)
    metrics, progress = trainer.train_step(1, None)
    assert metrics["entropy"] > 0 and "| entropy " in progress


@pytest.mark.parametrize("stage", ["ppo", "grpo"])
def test_rl_trainers_reject_a_negative_entropy_coef(tmp_path, stage):
    with pytest.raises(ValueError, match="entropy_coef"):
        _rl_trainer(tmp_path, stage, entropy_coef=-1.0)
