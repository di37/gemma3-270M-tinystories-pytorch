"""Reward model: the margin ranking loss next to the default Bradley-Terry loss."""
import pytest
import torch


def test_margin_ranking_loss_on_hand_computed_numbers():
    from alignment.models.reward_model import margin_ranking_loss
    chosen = torch.tensor([3.0, 0.5, 0.0])
    rejected = torch.tensor([1.0, 0.0, 1.0])
    # margin 1: max(0, 1 - 2) = 0, max(0, 1 - 0.5) = 0.5, max(0, 1 + 1) = 2 -> mean 2.5 / 3
    assert margin_ranking_loss(chosen, rejected, margin=1.0).item() == pytest.approx(2.5 / 3)
    assert margin_ranking_loss(chosen, rejected, margin=0.0).item() == pytest.approx(1 / 3)


def test_pairwise_loss_dispatches_by_name_and_defaults_to_bradley_terry():
    from alignment.models.reward_model import bradley_terry_loss, margin_ranking_loss, pairwise_loss
    chosen, rejected = torch.randn(5), torch.randn(5)
    assert torch.equal(pairwise_loss(chosen, rejected), bradley_terry_loss(chosen, rejected))
    assert torch.equal(pairwise_loss(chosen, rejected, "margin", 2.0), margin_ranking_loss(chosen, rejected, 2.0))


def test_pairwise_loss_validation():
    from alignment.models.reward_model import check_loss_settings
    check_loss_settings("bradley_terry", 1.0)
    check_loss_settings("margin", 0.0)
    with pytest.raises(ValueError, match="loss"):
        check_loss_settings("hinge", 1.0)
    with pytest.raises(ValueError, match="margin"):
        check_loss_settings("margin", -1.0)


def test_margin_loss_gradient_stops_once_the_margin_is_met():
    from alignment.models.reward_model import margin_ranking_loss
    chosen = torch.tensor([2.5, 0.2], requires_grad=True)
    rejected = torch.tensor([0.0, 0.0])
    margin_ranking_loss(chosen, rejected, margin=1.0).backward()
    assert chosen.grad.tolist() == pytest.approx([0.0, -0.5])


def _reward_trainer(tmp_path, **overrides):
    import argparse
    import json

    from alignment.models.checkpoints import save_lm
    from alignment.trainers.reward import RewardModelTrainer
    from alignment_fixtures import SAMPLE_TEXT, TINY_CONFIG, tiny_model
    from core.runtime import Runtime

    data = tmp_path / "pairs.txt"
    data.write_text(SAMPLE_TEXT * 4)
    sft = tmp_path / "sft.pt"
    save_lm(sft, tiny_model(), TINY_CONFIG)
    cfg = {k: v for k, v in json.loads(open("config/reward_config.json").read()).items() if not k.startswith("_")}
    cfg.update(batch_size=2, train_skip=0, **overrides)
    args = argparse.Namespace(sft=str(sft), model_config=None, train_file=str(data), valid_file=str(data),
                              limit=8, max_steps=1, out=str(tmp_path / "rm.pt"))
    return RewardModelTrainer(args, cfg, Runtime.resolve("cpu"))


def test_reward_trainer_uses_the_configured_loss(tmp_path, monkeypatch):
    import alignment.trainers.reward as reward_trainer
    with pytest.raises(ValueError, match="loss"):
        _reward_trainer(tmp_path, loss="hinge")
    calls = []
    real = reward_trainer.pairwise_loss
    monkeypatch.setattr(reward_trainer, "pairwise_loss",
                        lambda c, r, name, m: calls.append((name, m)) or real(c, r, name, m))
    for overrides, expected in (({}, ("bradley_terry", 1.0)), ({"loss": "margin", "margin": 0.5}, ("margin", 0.5))):
        trainer = _reward_trainer(tmp_path, **overrides)
        trainer.setup_optimization(1)
        metrics, _ = trainer.train_step(1, next(iter(trainer.batches())))
        assert calls[-1] == expected and metrics["loss"] >= 0
