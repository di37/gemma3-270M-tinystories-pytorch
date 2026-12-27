"""Hidden states, reward model, value head and fp32 log-probs."""
import math

import pytest
import torch
import torch.nn.functional as F

from alignment_fixtures import EOS, tiny_model


def test_hidden_states_reproduce_the_model_logits():
    model = tiny_model()
    x = torch.randint(0, 50257, (2, 40))       # longer than the sliding window (32)
    with torch.no_grad():
        logits, _ = model(x)
        h = model.hidden_states(x)
        again = model.out_head(h.to(model.cfg["dtype"]))
    assert h.shape == (2, 40, 64)
    assert torch.allclose(again, logits, atol=1e-6)
    assert torch.equal(model.logits(h), logits)


# ---------- reward model ----------

def test_pool_last_picks_the_last_real_token():
    from alignment.models.reward_model import pool_last
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    pooled = pool_last(hidden, mask)
    assert torch.equal(pooled, torch.stack([hidden[0, 2], hidden[1, 4]]))


def test_reward_score_ignores_right_padding_even_though_pad_equals_eos():
    from alignment.models.reward_model import RewardModel
    rm = RewardModel(tiny_model()).eval()
    seq = [11, 12, 13, EOS]                     # a real end-of-text as the last real token
    alone = torch.tensor([seq])
    padded = torch.tensor([seq + [EOS, EOS, EOS], [5] * 7])
    with torch.no_grad():
        r_alone = rm(alone, torch.ones_like(alone))
        r_padded = rm(padded, torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1] * 7]))
    assert r_alone.shape == (1,) and r_padded.shape == (2,)
    assert r_alone.dtype == torch.float32
    assert r_padded[0].item() == pytest.approx(r_alone[0].item(), abs=1e-5)


def test_bradley_terry_loss_value():
    from alignment.models.reward_model import bradley_terry_loss
    loss = bradley_terry_loss(torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0]))
    expected = (math.log(1 + math.exp(-2.0)) + math.log(2.0)) / 2
    assert loss.item() == pytest.approx(expected, rel=1e-6)


# ---------- policy with value head ----------

def test_value_head_gradient_does_not_reach_the_language_model():
    from alignment.models.policy import PolicyWithValue
    policy = PolicyWithValue(tiny_model())
    x = torch.randint(0, 50257, (2, 12))
    logits, values = policy(x)
    assert logits.shape == (2, 12, 50257) and values.shape == (2, 12)
    values.pow(2).mean().backward()             # a pure value loss
    assert policy.value_head.weight.grad is not None and policy.value_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in policy.lm.parameters())


def test_policy_logits_match_the_plain_model():
    from alignment.models.policy import PolicyWithValue
    lm = tiny_model()
    policy = PolicyWithValue(lm)
    x = torch.randint(0, 50257, (1, 9))
    with torch.no_grad():
        assert torch.allclose(policy(x)[0], lm(x)[0], atol=1e-6)


# ---------- log-probs ----------

def test_token_logprobs_are_fp32_even_from_bf16_logits():
    from alignment.rl.rollout import token_logprobs
    torch.manual_seed(0)
    logits = (torch.randn(2, 6, 50257) * 3).to(torch.bfloat16)
    ids = torch.randint(0, 50257, (2, 6))
    lp = token_logprobs(logits, ids)
    assert lp.dtype == torch.float32 and lp.shape == (2, 5)
    expected = F.log_softmax(logits.float(), dim=-1)[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    assert torch.allclose(lp, expected)
