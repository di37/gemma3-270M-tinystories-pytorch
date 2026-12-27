"""Sampling, prompt cycling, rollout packing, GAE, PPO and GRPO losses, evaluation metrics."""
import pytest
import torch
import torch.nn as nn

from alignment_fixtures import EOS


class PositionModel(nn.Module):
    """Fake LM: predicts token 7 for positions < 5 and end-of-text from position 5 on."""

    def __init__(self):
        super().__init__()
        self.cfg = {"context_length": 64, "vocab_size": 50257}

    def forward(self, input_ids, targets=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, 50257)
        next_pos = torch.arange(t) + 1
        logits[:, next_pos < 5, 7] = 10.0
        logits[:, next_pos >= 5, EOS] = 10.0
        return logits, None


# ---------- sampling ----------

def test_generate_stops_each_row_at_eos_with_right_padded_batching():
    from alignment.rl.sampling import generate
    out = generate(PositionModel(), [[1], [1, 2, 3]], max_new_tokens=20, temperature=1.0, top_k=1)
    assert out == [[7, 7, 7, 7, EOS], [7, 7, EOS]]


def test_generate_respects_max_new_tokens():
    from alignment.rl.sampling import generate
    out = generate(PositionModel(), [[1]], max_new_tokens=2, temperature=1.0, top_k=1)
    assert out == [[7, 7]]


def test_top_k_one_is_greedy():
    from alignment.rl.sampling import sample_next
    logits = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 4.9]])
    assert sample_next(logits, temperature=2.0, top_k=1).tolist() == [1, 0]


# ---------- prompts and packing ----------

def test_select_prompts_cycles_through_the_whole_pool_with_wrap_around():
    from alignment.rl.rollout import select_prompts
    pool = ["a", "b", "c", "d", "e"]
    assert [select_prompts(pool, s, 2) for s in range(4)] == [["a", "b"], ["c", "d"], ["e", "a"], ["b", "c"]]
    seen = {p for s in range(3) for p in select_prompts(pool, s, 2)}
    assert seen == set(pool)


def test_pack_marks_response_tokens_as_actions():
    from alignment.rl.rollout import pack
    batch = pack([[1, 2], [1, 2, 3]], [[4, EOS], [5]])
    assert batch["input_ids"].tolist() == [[1, 2, 4, EOS], [1, 2, 3, 5]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 1]]
    # action position t predicts token t+1
    assert batch["action_mask"].tolist() == [[0, 1, 1], [0, 0, 1]]
    short = pack([[1]], [[4]], )
    assert short["input_ids"].tolist() == [[1, 4]]


# ---------- rewards, GAE, PPO ----------

def test_kl_shaped_rewards_put_the_score_on_the_last_response_token():
    from alignment.rl.ppo import kl_shaped_rewards
    mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    logp = torch.tensor([[0.0, -1.0, -2.0, 0.0]])
    ref = torch.tensor([[0.0, -1.5, -1.0, 0.0]])
    r = kl_shaped_rewards(torch.tensor([3.0]), logp, ref, mask, kl_coef=0.1)
    assert torch.allclose(r, torch.tensor([[0.0, -0.05, 0.1 + 3.0, 0.0]]))


def test_gae_matches_hand_computed_values():
    from alignment.rl.ppo import gae
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    values = torch.tensor([[0.5, 0.4, 0.3]])
    mask = torch.ones(1, 3)
    adv, ret = gae(rewards, values, mask, gamma=1.0, lam=1.0)
    assert torch.allclose(adv, torch.tensor([[0.5, 0.6, 0.7]]))
    assert torch.allclose(ret, torch.tensor([[1.0, 1.0, 1.0]]))
    adv, _ = gae(rewards, values, mask, gamma=0.9, lam=0.8)
    assert torch.allclose(adv, torch.tensor([[0.12928, 0.374, 0.7]]), atol=1e-6)


def test_gae_does_not_bootstrap_from_padding():
    from alignment.rl.ppo import gae
    rewards = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0]])
    values = torch.tensor([[9.0, 0.5, 0.4, 0.3, 9.0]])      # 9.0 = garbage at prompt / pad positions
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]])
    adv, _ = gae(rewards, values, mask, gamma=1.0, lam=1.0)
    assert torch.allclose(adv[0, 1:4], torch.tensor([0.5, 0.6, 0.7]))
    assert adv[0, 0] == 0 and adv[0, 4] == 0


def test_masked_whiten_has_zero_mean_unit_std_on_the_mask():
    from alignment.rl.masked import masked_whiten
    x = torch.tensor([[1.0, 2.0, 3.0, 100.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    w = masked_whiten(x, mask)
    assert w[0, :3].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert w[0, 3].item() == 0.0


def test_clipped_ppo_policy_loss_on_hand_computed_numbers():
    from alignment.rl.ppo import ppo_policy_loss
    logp = torch.log(torch.tensor([[1.5, 0.5]]))
    old = torch.zeros(1, 2)
    adv = torch.tensor([[1.0, -1.0]])
    loss, clipfrac = ppo_policy_loss(logp, old, adv, torch.ones(1, 2), clip_eps=0.2)
    # token 1: -min(1.5*1, 1.2*1) = -1.2 ; token 2: -min(0.5*-1, 0.8*-1) = 0.8
    assert loss.item() == pytest.approx(-0.2, abs=1e-6)
    assert clipfrac.item() == pytest.approx(1.0)


def test_ppo_value_loss_is_clipped_around_old_values():
    from alignment.rl.ppo import ppo_value_loss
    values = torch.tensor([[2.0]])
    old = torch.tensor([[0.0]])
    ret = torch.tensor([[1.0]])
    # unclipped (2-1)^2 = 1, clipped value 0.2 -> (0.2-1)^2 = 0.64; take the max, times 0.5
    assert ppo_value_loss(values, old, ret, torch.ones(1, 1), clip=0.2).item() == pytest.approx(0.5)


# ---------- GRPO ----------

def test_grpo_group_advantages_have_zero_mean_per_group():
    from alignment.rl.grpo import group_advantages
    adv = group_advantages(torch.tensor([1.0, 2.0, 3.0, 5.0, 5.0, 5.0]), group_size=3)
    assert torch.allclose(adv[:3], torch.tensor([-1.0, 0.0, 1.0]), atol=1e-4)
    assert torch.allclose(adv[3:], torch.zeros(3))
    assert adv.view(2, 3).mean(dim=1).abs().max() < 1e-6


def test_grpo_kl_estimator_is_zero_at_reference_and_positive_elsewhere():
    from alignment.rl.grpo import kl_k3
    lp = torch.tensor([-1.0, -2.0])
    assert torch.allclose(kl_k3(lp, lp), torch.zeros(2))
    assert (kl_k3(lp, lp + 0.3) > 0).all()


def test_grpo_loss_broadcasts_sequence_advantage_to_its_tokens():
    from alignment.rl.grpo import grpo_loss
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    loss, stats = grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor([1.0, -1.0]), mask,
                            clip_eps=0.2, kl_coef=0.1)
    # ratio = 1, KL = 0: per-sequence mean of -A, then batch mean -> (-1 + 1) / 2 = 0
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    assert torch.allclose(logp.grad, torch.tensor([[-0.25, -0.25, 0.0], [0.5, 0.0, 0.0]]))
    assert stats["kl"] == pytest.approx(0.0)


# ---------- metrics ----------

def test_word_coverage_is_case_insensitive_whole_word():
    from alignment.evaluation.metrics import word_coverage
    story = "The Dog ran to the ball. A hotdog was there."
    assert word_coverage(story, ["dog", "Ball", "run"]) == pytest.approx(2 / 3)
    assert word_coverage("A hotdog.", ["dog"]) == 0.0
    assert word_coverage("anything", []) is None


def test_distinct_n():
    from alignment.evaluation.metrics import distinct_n
    assert distinct_n(["a b a b"], 1) == pytest.approx(0.5)
    assert distinct_n(["a b a b"], 2) == pytest.approx(2 / 3)
    assert distinct_n([""], 2) == 0.0


def test_value_gradient_does_not_shrink_the_lm_update():
    """Clipping LM and value head together would let a large value gradient scale the LM step down."""
    from alignment_fixtures import tiny_model
    from alignment.models.policy import PolicyWithValue
    from alignment.rl.ppo import clip_grad_norms

    torch.manual_seed(0)
    policy = PolicyWithValue(tiny_model())
    x = torch.randint(0, 100, (2, 12))

    logits, values = policy(x)
    pg_loss = logits.float().log_softmax(-1).mean()
    pg_loss.backward(retain_graph=True)
    clip_grad_norms(policy, max_norm=1.0)
    lm_only = [p.grad.clone() for p in policy.lm.parameters()]

    policy.zero_grad()
    (pg_loss + 1e4 * values.pow(2).mean()).backward()        # huge value loss
    lm_norm, value_norm = clip_grad_norms(policy, max_norm=1.0)
    assert value_norm > 1.0                                   # value head was clipped on its own
    assert all(torch.allclose(a, p.grad) for a, p in zip(lm_only, policy.lm.parameters(), strict=True))
