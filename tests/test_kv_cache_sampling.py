"""The batched alignment sampler with ``use_cache=True``, the ``top_p`` passthrough and the config switch."""
import pytest
import torch

from alignment_fixtures import EOS, tiny_model

PROMPTS = [[11, 12, 13], [5] * 40, [7, 8, 9, 10, 11, 12, 13], [21] * 33]


def _generate(model, use_cache, seed=None, **kwargs):
    from alignment.rl.sampling import generate
    if seed is not None:
        torch.manual_seed(seed)
    return generate(model, PROMPTS, use_cache=use_cache, **kwargs)


def test_greedy_batched_sampling_with_cache_equals_without():
    model = tiny_model().eval()
    expected = _generate(model, False, max_new_tokens=50, temperature=0)
    got = _generate(model, True, max_new_tokens=50, temperature=0)
    assert got == expected
    assert [len(r) for r in got] == [50] * 4


def test_seeded_batched_sampling_with_cache_equals_without():
    model = tiny_model().eval()
    expected = _generate(model, False, seed=3, max_new_tokens=40, temperature=1.0, top_k=50)
    got = _generate(model, True, seed=3, max_new_tokens=40, temperature=1.0, top_k=50)
    assert got == expected


def test_cached_sampling_stops_rows_at_eos():
    model = tiny_model().eval()
    stop = _generate(model, False, max_new_tokens=12, temperature=0)[0][2]    # row 0 stops after 3 tokens
    expected = _generate(model, False, max_new_tokens=12, temperature=0, eos_id=stop)
    got = _generate(model, True, max_new_tokens=12, temperature=0, eos_id=stop)
    assert got == expected
    assert len(got[0]) <= 3 and got[0][-1] == stop
    assert _generate(model, True, max_new_tokens=12, temperature=0, eos_id=EOS) == _generate(
        model, False, max_new_tokens=12, temperature=0, eos_id=EOS)


def test_cached_sampling_under_bf16_autocast_matches_uncached():
    model = tiny_model().eval()
    ctx = torch.autocast("cpu", dtype=torch.bfloat16)
    expected = _generate(model, False, max_new_tokens=20, temperature=0, ctx=ctx)
    got = _generate(model, True, max_new_tokens=20, temperature=0, ctx=ctx)
    agree = sum(a == b for e, g in zip(expected, got, strict=True) for a, b in zip(e, g, strict=True))
    assert agree / sum(len(e) for e in expected) > 0.9     # bf16 rounding may flip a near-tie


def test_cached_sampling_checks_the_context_length():
    from alignment.rl.sampling import generate
    with pytest.raises(ValueError, match="context_length"):
        generate(tiny_model(), [[1] * 250], max_new_tokens=10, use_cache=True)


def test_top_p_is_passed_through_only_when_set(monkeypatch):
    import alignment.rl.sampling as sampling
    calls = []

    def fake(logits, temperature=1.0, top_k=None, **kwargs):
        calls.append(kwargs)
        return logits.argmax(-1)

    monkeypatch.setattr(sampling, "_sample_next", fake)
    logits = torch.randn(2, 5)
    sampling.sample_next(logits, 1.0, None)
    sampling.sample_next(logits, 1.0, None, top_p=0.9)
    assert calls == [{}, {"top_p": 0.9}]
    calls.clear()
    sampling.generate(tiny_model().eval(), [[1, 2]], max_new_tokens=2, top_p=0.5, use_cache=True)
    assert calls == [{"top_p": 0.5}] * 2


@pytest.mark.parametrize("cfg, expected", [({}, False), ({"use_kv_cache": False}, False),
                                           ({"use_kv_cache": True}, True)])
def test_kv_cache_enabled_reads_the_optional_config_key(cfg, expected):
    from alignment.rl.sampling import kv_cache_enabled
    assert kv_cache_enabled(cfg) is expected


def test_kv_cache_enabled_rejects_non_booleans():
    from alignment.rl.sampling import kv_cache_enabled
    with pytest.raises(ValueError, match="use_kv_cache"):
        kv_cache_enabled({"use_kv_cache": "yes"})
