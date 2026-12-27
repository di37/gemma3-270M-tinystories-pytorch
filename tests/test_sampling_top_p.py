"""core/sampling.py: top-p (nucleus) sampling, alone and combined with temperature and top-k."""
import pytest
import torch


def _probs_logits(*probs):
    return torch.log(torch.tensor([list(probs)]))


def test_top_p_keeps_the_smallest_set_that_reaches_p_including_the_crossing_token():
    from core.sampling import top_p_filter
    logits = _probs_logits(0.5, 0.3, 0.15, 0.05)
    kept = torch.isfinite(top_p_filter(logits, 0.7))
    # 0.5 < 0.7, 0.5 + 0.3 = 0.8 >= 0.7: the token that crosses p is kept, the rest dropped
    assert kept.tolist() == [[True, True, False, False]]
    assert torch.isfinite(top_p_filter(logits, 0.5)).tolist() == [[True, False, False, False]]


def test_top_p_is_computed_per_row_and_ignores_token_order():
    from core.sampling import top_p_filter
    logits = torch.cat([_probs_logits(0.05, 0.15, 0.3, 0.5), _probs_logits(0.25, 0.25, 0.25, 0.25)])
    kept = torch.isfinite(top_p_filter(logits, 0.7))
    assert kept[0].tolist() == [False, False, True, True]
    assert kept[1].sum().item() == 3          # 0.25 * 3 = 0.75 >= 0.7


def test_top_p_one_keeps_everything_and_always_keeps_the_best_token():
    from core.sampling import top_p_filter
    logits = _probs_logits(0.6, 0.3, 0.1)
    assert torch.equal(top_p_filter(logits, 1.0), logits)
    assert torch.isfinite(top_p_filter(logits, 1e-6)).tolist() == [[True, False, False]]


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_top_p_rejects_values_outside_the_unit_interval(bad):
    from core.sampling import sample_next
    with pytest.raises(ValueError, match="top_p"):
        sample_next(torch.zeros(1, 3), temperature=1.0, top_p=bad)


def test_sample_next_with_top_p_only_draws_from_the_nucleus():
    from core.sampling import sample_next
    torch.manual_seed(0)
    logits = _probs_logits(0.5, 0.3, 0.15, 0.05).repeat(500, 1)
    draws = sample_next(logits, temperature=1.0, top_p=0.7)
    assert set(draws.tolist()) == {0, 1}


def test_top_p_combines_with_top_k_and_temperature():
    from core.sampling import sample_next
    torch.manual_seed(0)
    logits = _probs_logits(0.4, 0.3, 0.2, 0.1).repeat(500, 1)
    # top_k=3 removes token 3, top_p=0.95 on the renormalised (0.44, 0.33, 0.22) keeps all three
    assert set(sample_next(logits, 1.0, top_k=3, top_p=0.95).tolist()) == {0, 1, 2}
    # a low temperature sharpens the distribution so the nucleus shrinks to the best token
    assert set(sample_next(logits, 0.05, top_p=0.9).tolist()) == {0}


def test_default_sampling_is_unchanged_by_the_new_argument():
    from core.sampling import sample_next
    logits = torch.randn(4, 50)
    torch.manual_seed(1)
    a = sample_next(logits, 0.8, 10)
    torch.manual_seed(1)
    b = sample_next(logits, 0.8, 10, top_p=None)
    assert torch.equal(a, b)
    assert torch.equal(sample_next(logits, 0.0, top_p=0.5), logits.argmax(-1))
