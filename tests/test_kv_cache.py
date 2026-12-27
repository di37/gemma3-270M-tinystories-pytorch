"""Unit tests of the per-layer KV caches, their masks, RoPE rows and the memory arithmetic (block/kv_cache.py)."""
import pytest
import torch

from alignment_fixtures import TINY_CONFIG
from block.kv_cache import (
    KVCache,
    ModelCache,
    RollingKVCache,
    apply_rope_rows,
    kv_cache_bytes,
    new_model_cache,
    rope_rows,
)
from block.rope import apply_rope, compute_rope_params

B, G, D = 2, 1, 8


def _kv(n, start=0):
    """Keys/values whose every entry equals its slot, so the kept slots can be read back."""
    slots = torch.arange(start, start + n)
    x = slots.float().view(1, 1, n, 1).expand(B, G, n, D).contiguous()
    return x, x.clone(), slots


def _fill(cache, n, chunk=1):
    """Appends slots 0..n-1 in chunks; returns the final cache."""
    for start in range(0, n, chunk):
        cache, _, _ = cache.append(*_kv(min(chunk, n - start), start))
    return cache


def test_global_cache_keeps_every_entry_and_returns_the_working_set():
    cache = KVCache(keys=None, values=None, slots=torch.empty(0, dtype=torch.long))
    cache = _fill(cache, 5)
    new, k_all, v_all = cache.append(*_kv(3, 5))
    assert new.size == 8 and new.slots.tolist() == list(range(8))
    assert k_all.shape == (B, G, 8, D) and torch.equal(k_all, v_all)
    assert cache.size == 5                       # append returned a new object, the old one is unchanged


def test_rolling_cache_never_holds_more_than_the_window():
    window = 4
    cache = RollingKVCache(keys=None, values=None, slots=torch.empty(0, dtype=torch.long), window=window)
    for start in range(10):
        cache, k_all, _ = cache.append(*_kv(1, start))
        assert cache.size <= window
        assert k_all.size(2) == min(start, window) + 1       # attention sees the old window plus the new token
    assert cache.slots.tolist() == [6, 7, 8, 9]
    assert cache.keys[0, 0, :, 0].tolist() == [6.0, 7.0, 8.0, 9.0]


def test_rolling_cache_trims_after_a_long_chunk():
    cache = RollingKVCache(keys=None, values=None, slots=torch.empty(0, dtype=torch.long), window=4)
    cache, k_all, _ = cache.append(*_kv(9))
    assert k_all.size(2) == 9 and cache.slots.tolist() == [5, 6, 7, 8]


def test_sinks_pin_the_first_tokens():
    cache = RollingKVCache(keys=None, values=None, slots=torch.empty(0, dtype=torch.long), window=3,
                           num_sink_tokens=2)
    cache = _fill(cache, 12, chunk=1)
    assert cache.slots.tolist() == [0, 1, 9, 10, 11]
    assert cache.size == 2 + 3
    assert _fill(RollingKVCache(keys=None, values=None, slots=torch.empty(0, dtype=torch.long), window=3,
                                num_sink_tokens=2), 12, chunk=5).slots.tolist() == [0, 1, 9, 10, 11]


@pytest.mark.parametrize("window, sinks", [(0, 0), (4, -1)])
def test_rolling_cache_rejects_bad_sizes(window, sinks):
    with pytest.raises(ValueError, match="window"):
        RollingKVCache(None, None, torch.empty(0, dtype=torch.long), window=window, num_sink_tokens=sinks)


def test_global_mask_is_causal_and_local_mask_slides():
    q = torch.arange(4, 7)
    k = torch.arange(0, 7)
    offsets = torch.zeros(1, dtype=torch.long)
    glob = KVCache(None, None, torch.empty(0, dtype=torch.long)).mask(q, k, offsets)
    loc = RollingKVCache(None, None, torch.empty(0, dtype=torch.long), window=3).mask(q, k, offsets)
    assert glob.shape == (1, 1, 3, 7)
    assert glob[0, 0].int().tolist() == [[0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 1], [0] * 7]
    assert loc[0, 0].int().tolist() == [[1, 1, 0, 0, 0, 1, 1], [1, 1, 1, 0, 0, 0, 1], [1, 1, 1, 1, 0, 0, 0]]


def test_mask_matches_the_uncached_model_masks():
    from alignment_fixtures import tiny_model
    model = tiny_model()
    seq = 40
    mask_global, mask_local = model._create_masks(seq, torch.device("cpu"))
    slots = torch.arange(seq)
    offsets = torch.zeros(1, dtype=torch.long)
    empty = torch.empty(0, dtype=torch.long)
    w = TINY_CONFIG["sliding_window"]
    assert torch.equal(KVCache(None, None, empty).mask(slots, slots, offsets)[0, 0], mask_global)
    assert torch.equal(RollingKVCache(None, None, empty, window=w).mask(slots, slots, offsets)[0, 0], mask_local)


def test_sink_mask_lets_every_query_see_the_sinks():
    q = torch.arange(8, 10)
    k = torch.arange(0, 10)
    mask = RollingKVCache(None, None, torch.empty(0, dtype=torch.long), window=3, num_sink_tokens=2).mask(
        q, k, torch.zeros(1, dtype=torch.long))
    assert mask[0, 0].int().tolist() == [[0, 0, 1, 1, 1, 1, 0, 0, 0, 1], [0, 0, 1, 1, 1, 1, 1, 0, 0, 0]]


def test_padding_mask_hides_left_padding_except_from_itself():
    q = torch.arange(0, 4)
    offsets = torch.tensor([0, 2])
    mask = KVCache(None, None, torch.empty(0, dtype=torch.long)).mask(q, q, offsets)
    assert mask.shape == (2, 1, 4, 4)
    assert mask[1, 0].int().tolist() == [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 0, 0]]
    assert torch.equal(mask[0, 0], torch.triu(torch.ones(4, 4, dtype=torch.bool), 1))


def test_rope_rows_equal_the_table_and_extend_past_it():
    cos, sin = compute_rope_params(head_dim=D, theta_base=10_000.0, context_length=16)
    positions = torch.tensor([[3, 4, 5], [0, 1, 2]])
    c, s = rope_rows(cos, sin, positions, max_position=5, theta_base=10_000.0)
    assert c.shape == (2, 1, 3, D) and torch.equal(c[0, 0], cos[3:6]) and torch.equal(s[1, 0], sin[0:3])
    far = torch.tensor([[20, 21]])
    c_far, _ = rope_rows(cos, sin, far, max_position=21, theta_base=10_000.0)
    big_cos, _ = compute_rope_params(head_dim=D, theta_base=10_000.0, context_length=32)
    assert torch.allclose(c_far[0, 0], big_cos[20:22], atol=1e-6)


def test_apply_rope_rows_is_apply_rope_at_the_same_positions():
    cos, sin = compute_rope_params(head_dim=D, theta_base=10_000.0, context_length=16)
    x = torch.randn(2, 3, 5, D)
    c, s = rope_rows(cos, sin, torch.arange(5).expand(2, 5), max_position=4, theta_base=10_000.0)
    assert torch.equal(apply_rope_rows(x, c, s), apply_rope(x, cos, sin))


def test_new_model_cache_builds_one_cache_per_layer():
    cfg = {**TINY_CONFIG, "n_layers": 3, "layer_types": ["sliding_attention", "full_attention", "sliding_attention"]}
    cache = new_model_cache(cfg, batch_size=2, device=torch.device("cpu"))
    assert isinstance(cache, ModelCache) and cache.next_slot == 0 and cache.offsets.tolist() == [0, 0]
    kinds = [type(layer) for layer in cache.layers]
    assert kinds == [RollingKVCache, KVCache, RollingKVCache]
    assert cache.layers[0].window == cfg["sliding_window"]


def test_streaming_cache_bounds_the_global_layers_too():
    cache = new_model_cache(TINY_CONFIG, batch_size=1, device=torch.device("cpu"), num_sink_tokens=4)
    glob = cache.layers[1]
    assert isinstance(glob, RollingKVCache)
    assert glob.num_sink_tokens == 4 and glob.window == TINY_CONFIG["context_length"] - 4
    assert cache.layers[0].num_sink_tokens == 4


@pytest.mark.parametrize("kwargs, message", [
    ({"num_sink_tokens": -1}, "num_sink_tokens"),
    ({"num_sink_tokens": 256}, "num_sink_tokens"),
    ({"offsets": torch.tensor([0, 1, 2])}, "offsets"),
    ({"offsets": torch.tensor([0, -1])}, "offsets"),
    ({"offsets": torch.tensor([0, 2]), "num_sink_tokens": 2}, "sink"),
])
def test_new_model_cache_rejects_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        new_model_cache(TINY_CONFIG, batch_size=2, device=torch.device("cpu"), **kwargs)


def test_memory_arithmetic_matches_hand_numbers():
    full = {"n_kv_groups": 1, "head_dim": 256, "sliding_window": 512, "context_length": 32768, "dtype": "bfloat16",
            "layer_types": ["sliding_attention"] * 15 + ["full_attention"] * 3}
    per_token_layer = 2 * 1 * 256 * 2          # K and V, one kv head, head_dim 256, bf16 = 1024 bytes
    out = kv_cache_bytes(full, batch_size=1, seq_len=32768)
    assert out["local"] == 15 * 512 * per_token_layer == 7_864_320            # 7.5 MiB
    assert out["global"] == 3 * 32768 * per_token_layer == 100_663_296        # 96 MiB
    assert out["total"] == out["local"] + out["global"]
    assert out["all_global"] == 18 * 32768 * per_token_layer == 603_979_776   # 576 MiB without the rolling buffer
    short = kv_cache_bytes(full, batch_size=4, seq_len=100, bytes_per_value=4)
    assert short["local"] == 4 * 15 * 100 * 2 * 256 * 4 and short["all_global"] == short["total"]


def test_memory_arithmetic_with_sinks_and_torch_dtype():
    cfg = {"n_kv_groups": 2, "head_dim": 4, "sliding_window": 8, "context_length": 64, "dtype": torch.float32,
           "layer_types": ["sliding_attention", "full_attention"]}
    out = kv_cache_bytes(cfg, batch_size=1, seq_len=1000, num_sink_tokens=2)
    per = 2 * 2 * 4 * 4
    assert out["local"] == (8 + 2) * per and out["global"] == 64 * per
    with pytest.raises(ValueError, match="seq_len"):
        kv_cache_bytes(cfg, batch_size=1, seq_len=0)
