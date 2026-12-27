"""Gemma3Model with a KV cache: cached logits and tokens equal the uncached ones (float32, CPU)."""
import pytest
import torch

from alignment_fixtures import TINY_CONFIG, tiny_model
from architecture.gemma3 import Gemma3Model
from block.kv_cache import KVCache, RollingKVCache

ATOL = 1e-5
W = TINY_CONFIG["sliding_window"]           # 32
CTX = TINY_CONFIG["context_length"]         # 256


def _gqa_model(seed=0):
    """Two key/value heads shared by four query heads (grouped-query, not multi-query), three layers."""
    torch.manual_seed(seed)
    cfg = {**TINY_CONFIG, "n_kv_groups": 2, "n_layers": 3,
           "layer_types": ["sliding_attention", "full_attention", "sliding_attention"], "dtype": torch.float32}
    return Gemma3Model(cfg).eval()


def _run_in_chunks(model, ids, chunks):
    """Feeds ``ids`` through ``forward_step`` in the given chunk sizes; returns the concatenated logits."""
    cache = model.new_cache(ids.size(0))
    pieces, start = [], 0
    for size in chunks:
        logits, cache = model.forward_step(ids[:, start:start + size], cache)
        pieces.append(logits)
        start += size
    assert start == ids.size(1)
    return torch.cat(pieces, dim=1), cache


@pytest.mark.parametrize("make_model", [lambda: tiny_model().eval(), _gqa_model])
@pytest.mark.parametrize("chunks", [[CTX], [1] * 100, [10] + [1] * 60 + [37, 5], [W + 7, W, 3, 1, 1]])
def test_cached_logits_equal_uncached_logits(make_model, chunks):
    model = make_model()
    ids = torch.randint(0, 50257, (2, sum(chunks)), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected, _ = model(ids)
        got, cache = _run_in_chunks(model, ids, chunks)
    assert sum(chunks) > W                    # always longer than the sliding window
    assert torch.allclose(got, expected, atol=ATOL, rtol=0)
    assert cache.next_slot == sum(chunks)


def test_layer_caches_after_a_long_sequence():
    model = _gqa_model()
    ids = torch.randint(0, 50257, (2, 100), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        _, cache = _run_in_chunks(model, ids, [40] + [1] * 60)
    local, glob = cache.layers[0], cache.layers[1]
    assert isinstance(local, RollingKVCache) and isinstance(glob, KVCache)
    assert local.size == W and local.slots.tolist() == list(range(100 - W, 100))
    assert glob.size == 100
    # grouped-query: the cache holds the n_kv_groups heads, not the expanded n_heads
    assert glob.keys.shape == (2, 2, 100, TINY_CONFIG["head_dim"]) == glob.values.shape
    assert tiny_model().new_cache(1).layers[1].keys is None


def test_mqa_cache_holds_one_kv_head():
    model = tiny_model().eval()
    with torch.no_grad():
        _, cache = model.forward_step(torch.tensor([[1, 2, 3, 4]]), model.new_cache(1))
    assert cache.layers[1].keys.shape == (1, 1, 4, TINY_CONFIG["head_dim"])


def test_forward_step_does_not_change_the_cache_it_was_given():
    model = tiny_model().eval()
    with torch.no_grad():
        _, cache = model.forward_step(torch.tensor([[1, 2, 3]]), model.new_cache(1))
        before = cache.layers[1].keys.clone()
        _, newer = model.forward_step(torch.tensor([[4]]), cache)
    assert cache.next_slot == 3 and cache.layers[1].size == 3 and torch.equal(cache.layers[1].keys, before)
    assert newer.next_slot == 4 and newer.layers[1].size == 4


@pytest.mark.parametrize("prompt_len, new_tokens", [(5, 60), (CTX - 10, 30), (CTX + 4, 3)])
def test_greedy_generate_with_cache_equals_without(prompt_len, new_tokens):
    """Covers prompts shorter than the window, and runs that go past the context (where both crop)."""
    model = tiny_model().eval()
    prompt = torch.randint(0, 50257, (2, prompt_len), generator=torch.Generator().manual_seed(3))
    expected = model.generate(prompt, new_tokens, temperature=0)
    got = model.generate(prompt, new_tokens, temperature=0, use_cache=True)
    assert torch.equal(got, expected)


def test_seeded_sampling_with_cache_equals_without():
    model = tiny_model().eval()
    prompt = torch.tensor([[11, 12, 13], [14, 15, 16]])
    torch.manual_seed(7)
    expected = model.generate(prompt, 40, temperature=0.8, top_k=20)
    torch.manual_seed(7)
    got = model.generate(prompt, 40, temperature=0.8, top_k=20, use_cache=True)
    assert torch.equal(got, expected)


def test_cached_generate_stops_at_eos_like_uncached():
    from alignment_fixtures import EOS
    model = tiny_model().eval()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.weight[EOS] = 1.0
    prompt = torch.tensor([[5, 6], [7, 8]])
    out = model.generate(prompt, 10, temperature=0, eos_id=EOS, use_cache=True)
    assert out.shape == (2, 3) and out[:, -1].tolist() == [EOS, EOS]


def test_streaming_with_sinks_runs_past_the_context_with_a_bounded_cache():
    model = tiny_model().eval()
    prompt = torch.randint(0, 50257, (1, 8), generator=torch.Generator().manual_seed(5))
    out = model.generate(prompt, CTX + 40, temperature=0, use_cache=True, num_sink_tokens=4)
    assert out.shape == (1, 8 + CTX + 40)
    with torch.no_grad():
        _, cache = model.forward_step(out[:, :CTX + 30], model.new_cache(1, num_sink_tokens=4))
    local, glob = cache.layers
    assert local.slots[:4].tolist() == [0, 1, 2, 3] and local.size == 4 + W
    assert glob.slots[:4].tolist() == [0, 1, 2, 3] and glob.size == CTX


def test_sinks_inside_the_context_match_a_masked_uncached_reference():
    """With S sinks a local layer attends to the sinks plus its window; check that against an explicit mask."""
    model = tiny_model().eval()
    sinks, seq = 3, 80
    ids = torch.randint(0, 50257, (1, seq), generator=torch.Generator().manual_seed(6))
    mask_global, mask_local = model._create_masks(seq, ids.device)
    mask_local = mask_local.clone()
    mask_local[:, :sinks] = mask_global[:, :sinks]           # sinks are always visible (but still causal)
    original = model._create_masks
    model._create_masks = lambda *_: (mask_global, mask_local)
    try:
        with torch.no_grad():
            expected, _ = model(ids)
    finally:
        model._create_masks = original
    cache = model.new_cache(1, num_sink_tokens=sinks)
    pieces = []
    with torch.no_grad():
        for start, size in ((0, 20), *((20 + i, 1) for i in range(seq - 20))):
            logits, cache = model.forward_step(ids[:, start:start + size], cache)
            pieces.append(logits)
    assert torch.allclose(torch.cat(pieces, dim=1), expected, atol=ATOL, rtol=0)


def test_left_padded_rows_match_their_unpadded_selves():
    model = tiny_model().eval()
    short = torch.randint(0, 50257, (1, 50), generator=torch.Generator().manual_seed(8))
    long = torch.randint(0, 50257, (1, 70), generator=torch.Generator().manual_seed(9))
    batch = torch.cat([torch.cat([torch.zeros(1, 20, dtype=torch.long), short], dim=1), long])
    cache = model.new_cache(2, offsets=torch.tensor([20, 0]))
    with torch.no_grad():
        logits, cache = model.forward_step(batch, cache)
        step, _ = model.forward_step(torch.tensor([[7], [7]]), cache)
        alone_short, _ = model(torch.cat([short, torch.tensor([[7]])], dim=1))
        alone_long, _ = model(torch.cat([long, torch.tensor([[7]])], dim=1))
    assert torch.allclose(logits[0, 20:], alone_short[0, :-1], atol=ATOL, rtol=0)
    assert torch.allclose(logits[1], alone_long[0, :-1], atol=ATOL, rtol=0)
    assert torch.allclose(step[0, 0], alone_short[0, -1], atol=ATOL, rtol=0)
    assert torch.allclose(step[1, 0], alone_long[0, -1], atol=ATOL, rtol=0)


def test_forward_step_rejects_a_sequence_past_the_context_without_sinks():
    model = tiny_model().eval()
    with pytest.raises(ValueError, match="context_length"):
        model.forward_step(torch.zeros(1, CTX + 1, dtype=torch.long), model.new_cache(1))


def test_generate_rejects_sinks_without_cache():
    with pytest.raises(ValueError, match="use_cache"):
        tiny_model().generate(torch.tensor([[1]]), 2, num_sink_tokens=2)
