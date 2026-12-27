# Chapter 6 — KV cache, rolling buffer and attention sinks

> You will make generation fast without changing what the model computes: cache each layer's keys and values, keep only a window of them in the sliding-window layers, and stream past the context with attention sinks.

**Time:** ~45 min reading, ~5 min running (tiny) or ~10 min (small).  **Needs:** Chapter 4 outputs (`runs/tutorial/$SIZE/pretrain/best_model_params.pt`); Chapter 5's generators.

## Why this matters

In Chapter 5 every step of `model.generate` re-ran the model on the whole sequence so far, to get the logits of one new position. For a 200-token story the model processes 1 + 2 + ... + 200 positions, about 20,000, when 200 would do. That waste is not academic: PPO and GRPO (Chapters 10 and 11) sample a batch of responses before every update, and without a cache sampling takes most of each step. A **KV cache** removes the waste. It is how every production language model generates text, and Gemma 3's design (multi-query attention and mostly sliding-window layers) is largely about making this cache small.

## The idea

**What can be reused.** In a causal transformer a token's keys and values at every layer depend only on that token and the tokens before it. When you append a token, nothing about the earlier tokens changes: their keys and values are exactly the ones you computed last step. Only the new token needs its query, key and value, and its query must attend to the keys and values of all earlier tokens. So you store them:

- **Prefill.** Run the prompt once, in one chunk, and store every layer's keys and values. This is ordinary parallel attention.
- **Decode.** For each new token, run only that token through the model. At every layer, compute its query, key and value, append the key and value to the cache, and attend the one query to everything cached.

The tokens are the same as without the cache: the same numbers are computed, just not recomputed (up to float rounding, because some sums are added in a different order). Per step, the work drops from a forward pass over t tokens to a forward pass over 1 token plus one attention row over t cached keys.

**What exactly is stored.** Gemma 3 normalises queries and keys (QK-norm) and then rotates them by their position (RoPE, Chapter 2). The rotation depends only on the token's absolute position, which never changes, so this repository caches keys **after** QK-norm and RoPE, already rotated, and never touches them again. Values are cached as projected.

**Multi-query attention keeps it small.** Gemma 3 270M has 4 query heads but a single key/value head (`n_kv_groups: 1`, Chapter 2). Attention expands the one key/value head to 4 copies at compute time; the cache stores the one head. That makes it 4 times smaller than with ordinary multi-head attention.

**The rolling buffer.** 15 of the 18 layers of Gemma 3 270M (5 of 6 in the small preset) use sliding-window attention: a query only sees the last `sliding_window` keys (512 in the full model, 128 in small, 32 in tiny). Keys further back can never be read again, so those layers keep a **rolling buffer** of the last `sliding_window` entries and drop the oldest as new ones arrive. Only the full-attention ("global") layers keep every token. For long sequences this is the difference between memory growing in all 18 layers and growing in 3.

**Slots, positions and padding.** Each fed token gets a slot: 0, 1, 2, ... A batch of prompts with different lengths is **left**-padded for the cache (so every row's newest token sits in the same column); a row padded by `offset` slots has RoPE position `slot - offset`, so its first real token is position 0 exactly as without padding, and padding slots are masked out.

**Attention sinks and streaming.** A model can only use positions up to its `context_length`. Past it, `generate` re-reads the last `context_length` tokens from position 0 at every step, which is exact but costs a whole forward pass per token. Xiao et al. (2023, "Efficient Streaming Language Models with Attention Sinks", known as StreamingLLM) observed that models put a lot of attention on the first few tokens of a sequence whatever they say, and that a cache which keeps those few **sink** tokens plus a window of recent tokens lets a model run on indefinitely with bounded memory. Here, `num_sink_tokens = S > 0` turns that on: every layer becomes a rolling buffer (the global layers with a window of `context_length - S`), and the first `S` slots are pinned in every buffer and stay visible to every query.

**Figure:** How a KV cache turns generation into one prefill and many one-token steps

```mermaid
flowchart TD
    A["Prompt ids, shape (B, T)"] --> B["model.new_cache: one empty cache per layer"]
    B --> C["Prefill: forward_step(prompt, cache)"]
    C --> D["Each layer: project q, k, v, apply QK-norm, rotate q and k by RoPE at their absolute position"]
    D --> E["Append k and v (1 key/value head) to this layer's cache"]
    E --> F["Sliding layer: RollingKVCache keeps the last sliding_window entries"]
    E --> G["Global layer: KVCache keeps every entry"]
    F --> H["New queries attend to the cached keys and values"]
    G --> H
    H --> I["Logits of the last position, then sample_next picks a token"]
    I --> J["Decode: forward_step(new token, cache), one token per step"]
    J --> D
```

## Code tour

### `block/kv_cache.py`: one cache per layer

[`block/kv_cache.py`](../block/kv_cache.py) holds three small frozen dataclasses. (Code excerpts in this chapter leave out docstrings and type hints.) Frozen means immutable: `append` returns a **new** cache and never edits the old one, so a cache you passed to `forward_step` is still valid afterwards (a test checks this).

- `KVCache` (full-attention layers): `keys` and `values` of shape `(B, n_kv_groups, S, head_dim)` and `slots`, the slot of every entry. `append(keys, values, slots)` concatenates the new entries and returns `(new cache, all keys, all values)`, the keys and values attention should use this step.
- `RollingKVCache(KVCache)` (sliding layers, and every layer when streaming): the same, plus `window` and `num_sink_tokens`. After each append it drops everything but the sinks and the last `window` entries:

```python
def _kept(self, keys, values, slots):
    sinks, window = self.num_sink_tokens, self.window
    if slots.numel() > sinks + window:
        if sinks:
            keys = torch.cat([keys[:, :, :sinks], keys[:, :, -window:]], dim=2)
            values = torch.cat([values[:, :, :sinks], values[:, :, -window:]], dim=2)
            slots = torch.cat([slots[:sinks], slots[-window:]])
        else:                                   # views: the next append copies them anyway
            keys, values, slots = keys[:, :, -window:], values[:, :, -window:], slots[-window:]
    return replace(self, keys=keys, values=values, slots=slots)
```

- `ModelCache`: the tuple of layer caches, the per-row `offsets` (left padding), `next_slot` (tokens fed so far) and `num_sink_tokens`.

Each cache also builds its own attention mask (`mask`): future keys, keys at least `window` slots back (except sinks) and padding keys are blocked. For a sliding layer this is exactly the uncached `mask_local` rule from Chapter 2, which is why the cached and uncached logits agree.

### Attention with a cache

[`block/attention.py`](../block/attention.py) splits the old `forward` into `_project` (projections and QK-norm) and `_attend` (scaled dot product, mask, softmax, output projection), so the cached path reuses both:

```python
def forward_cached(self, x, cache, step):
    queries, keys, values = self._project(x)
    queries = apply_rope_rows(queries, step.cos, step.sin)
    keys = apply_rope_rows(keys, step.cos, step.sin)
    cache, keys, values = cache.append(keys, values, step.slots)
    return self._attend(queries, keys, values, step.mask), cache
```

`step` is a `CachedStep`: the new tokens' slots, their mask over the cached plus new keys, and their RoPE rows (one row per batch row and token, because left-padded rows have different positions). The keys go into the cache already rotated. `_attend` expands the `n_kv_groups` cached heads to `n_heads` only for the computation.

### `Gemma3Model.new_cache`, `forward_step` and `generate(use_cache=True)`

[`architecture/gemma3.py`](../architecture/gemma3.py) adds two methods and never touches the training path:

- `new_cache(batch_size, offsets=None, num_sink_tokens=0)` builds one empty cache per layer: a `RollingKVCache` with `window=sliding_window` for sliding layers, a `KVCache` for global layers (a `RollingKVCache` with `window = context_length - S` when streaming).
- `forward_step(input_ids, cache, last_only=False)` embeds only the new tokens, computes their slots, masks and RoPE rows once per attention type, runs every block's `forward_cached`, and returns `(logits, new cache)`. With `last_only=True` it applies the output head to the last position only, which matters: the 50,257-wide output layer is most of the small model's compute. Without sinks it refuses to go past `context_length`.

`generate(..., use_cache=True)` prefills the prompt with one `forward_step`, then feeds one token per step. Past `context_length` without sinks it falls back to re-reading the last `context_length` tokens, exactly like the uncached loop, so the tokens stay identical. `generate(..., use_cache=True, num_sink_tokens=4)` streams instead.

### The alignment sampler and the `use_kv_cache` switch

[`alignment/rl/sampling.py`](../alignment/rl/sampling.py) has a second path, `_generate_cached`. It **left**-pads the prompts, prefills them in one `forward_step` with per-row `offsets`, then feeds one token per row per step; finished rows keep feeding but their output is ignored. Both paths draw the same random numbers in the same order, so a seeded run returns the same tokens. The switch is a key in the stage configs: `"use_kv_cache": false` in `ppo_config.json`, `grpo_config.json` and `eval_config.json` of every preset. `kv_cache_enabled(cfg)` reads it (absent means `false`; anything but a boolean is an error), `alignment/rl/rollout.py: sampling_settings` passes it to every PPO and GRPO rollout, and `alignment/evaluation/evaluator.py` to evaluation. The presets ship with `false` so that the logged runs of the later chapters reproduce the uncached baseline; flip it to `true` to sample faster with the same tokens.

### Memory: `kv_cache_bytes`

`kv_cache_bytes(cfg, batch_size, seq_len, bytes_per_value=None, num_sink_tokens=0)` is the arithmetic. Every cached token costs `2 x n_kv_groups x head_dim x bytes_per_value` per layer and row (keys plus values); a sliding layer holds `min(seq_len, sliding_window + sinks)` tokens and a global layer `seq_len`. It returns the `local`, `global` and `total` bytes, and `all_global`, what the cache would hold if every layer kept every token.

## Run it

Every command runs from the repository root. Set the size preset and the device once:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** This chapter reads Chapter 4's checkpoint; this creates it if it is missing:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto pretrain --device "$DEVICE"
```

The outputs below come from the small preset's chain (`tutorial/code/rebuild.py --size small`) on an Apple M4 Max.

### Look inside the cache

[`inspect_cache.py`](code/kv_cache/inspect_cache.py) loads your model in float32, feeds the first `sliding_window + 72` tokens of a validation story in one chunk (the prefill), then 8 more tokens one at a time, and prints every layer's cache. Then it runs the same tokens through the plain `forward` and compares the logits:

```bash
.venv/bin/python tutorial/code/kv_cache/inspect_cache.py --size "$SIZE" --device cpu
```

```text
[cpu] prompt of 200 tokens in one chunk, then 8 tokens one at a time; sliding_window 128, 1 key/value head of 64
next_slot = 208 tokens fed
  layer 0 sliding_attention RollingKVCache, window 128  keys (1, 1, 128, 64)  slots 80..207 (128 kept)
  layer 1 sliding_attention RollingKVCache, window 128  keys (1, 1, 128, 64)  slots 80..207 (128 kept)
  layer 2 sliding_attention RollingKVCache, window 128  keys (1, 1, 128, 64)  slots 80..207 (128 kept)
  layer 3 sliding_attention RollingKVCache, window 128  keys (1, 1, 128, 64)  slots 80..207 (128 kept)
  layer 4 sliding_attention RollingKVCache, window 128  keys (1, 1, 128, 64)  slots 80..207 (128 kept)
  layer 5 full_attention    KVCache                     keys (1, 1, 208, 64)  slots 0..207 (208 kept)
max |cached - uncached| logit difference: 1.62e-05; same argmax at every position: True
```

Everything from the idea is visible. The keys have one head (`(1, 1, ...)`, multi-query attention). The five sliding layers hold exactly 128 entries, slots 80 to 207: the first 80 tokens rolled out. The global layer holds all 208. And the logits match the uncached model to 1.6e-5, float32 rounding from adding the same numbers in a different order, with the same most likely token at every position. With `SIZE=tiny` (window 32) you see a 32-entry buffer and a 112-entry global cache, and a difference of 1.4e-6.

### The tests that prove cached equals uncached

The repository's tests check the cache far more thoroughly than one prompt can: logits for many chunkings of a sequence (all at once, one token at a time, odd chunk sizes) against the uncached model, grouped-query as well as multi-query models, greedy and seeded sampling through both generators, left-padded rows against their unpadded selves, sinks inside the context against a masked reference, the memory arithmetic against hand-computed numbers, and that `forward_step` never modifies the cache it was given:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_kv_cache.py tests/test_kv_cache_model.py tests/test_kv_cache_sampling.py
```

```text
....................................................                     [100%]
52 passed in 20.56s
```

### Memory arithmetic

[`memory.py`](code/kv_cache/memory.py) prints `kv_cache_bytes` for one sequence of every preset in bf16 (2 bytes per value), with two what-ifs: no rolling buffer (every layer global), and no multi-query attention either (one key/value head per query head):

```bash
.venv/bin/python tutorial/code/kv_cache/memory.py
```

```text
tiny: 2 layers (1 sliding, 1 full), window 32, 1 KV head x 16 -> 64 bytes per token per layer, context 1,024
     512 tokens: local     2.0 KiB  global    32.0 KiB  total    34.0 KiB | every layer global    64.0 KiB  and 4 KV heads   256.0 KiB
   1,024 tokens: local     2.0 KiB  global    64.0 KiB  total    66.0 KiB | every layer global   128.0 KiB  and 4 KV heads   512.0 KiB
small: 6 layers (5 sliding, 1 full), window 128, 1 KV head x 64 -> 256 bytes per token per layer, context 1,024
     512 tokens: local   160.0 KiB  global   128.0 KiB  total   288.0 KiB | every layer global   768.0 KiB  and 4 KV heads     3.0 MiB
   1,024 tokens: local   160.0 KiB  global   256.0 KiB  total   416.0 KiB | every layer global     1.5 MiB  and 4 KV heads     6.0 MiB
full: 18 layers (15 sliding, 3 full), window 512, 1 KV head x 256 -> 1024 bytes per token per layer, context 32,768
     512 tokens: local     7.5 MiB  global     1.5 MiB  total     9.0 MiB | every layer global     9.0 MiB  and 4 KV heads    36.0 MiB
   1,024 tokens: local     7.5 MiB  global     3.0 MiB  total    10.5 MiB | every layer global    18.0 MiB  and 4 KV heads    72.0 MiB
   4,096 tokens: local     7.5 MiB  global    12.0 MiB  total    19.5 MiB | every layer global    72.0 MiB  and 4 KV heads   288.0 MiB
  32,768 tokens: local     7.5 MiB  global    96.0 MiB  total   103.5 MiB | every layer global   576.0 MiB  and 4 KV heads  2304.0 MiB
```

Check one line by hand. The full model caches 2 (keys and values) x 1 head x 256 channels x 2 bytes = 1,024 bytes per token per layer. At its full 32,768-token context, the 3 global layers hold 3 x 32,768 x 1 KiB = 96 MiB, and the 15 sliding layers hold 15 x 512 x 1 KiB = 7.5 MiB whatever the length: 103.5 MiB per sequence. If every layer kept every token it would be 18 x 32 MiB = 576 MiB, 5.6 times more; that factor tends to 18 / 3 = 6 for long sequences, the 5:1 sliding-to-global pattern at work. With one key/value head per query head on top, 2.3 GiB per sequence. Up to one window (512 tokens) the rolling buffer saves nothing: it only starts to matter once sequences are longer than the window. The tiny and small presets are so small that their caches are a few hundred KiB; their 50,257 x width embedding and output layers dominate the memory instead.

### Measured speed-ups

[`speed.py`](code/kv_cache/speed.py) times two things on each device, once without and once with the cache: `model.generate` on one prompt (greedy, 256 new tokens), and `sample_batch` from [`alignment/rl/rollout.py`](../alignment/rl/rollout.py), the exact call a PPO step makes, on 8 prompts of different lengths with the sampling settings of your preset's `ppo_config.json` and its `"use_kv_cache"` switched off and then on. It also checks that both paths produce the same tokens:

```bash
.venv/bin/python tutorial/code/kv_cache/speed.py --size "$SIZE" --devices cpu "$DEVICE"
```

```text
ppo_config.json sampling: {'max_new_tokens': 256, 'temperature': 1.0, 'top_k': 50, 'top_p': None, 'use_kv_cache': False}
[cpu] model.generate, 1 prompt, greedy, 256 tokens  no cache:   6.52 s ( 25.46 ms per new token)
[cpu] model.generate, 1 prompt, greedy, 256 tokens  KV cache:   1.35 s (  5.28 ms per new token)
[cpu] model.generate, 1 prompt, greedy, 256 tokens  speed-up 4.8x; same tokens: True
[cpu] PPO sample_batch, 8 prompts, ppo_config  no cache:  35.37 s ( 34.27 ms per new token)
[cpu] PPO sample_batch, 8 prompts, ppo_config  KV cache:   3.31 s (  3.21 ms per new token)
[cpu] PPO sample_batch, 8 prompts, ppo_config  speed-up 10.7x; same tokens: True
[mps] model.generate, 1 prompt, greedy, 256 tokens  no cache:   1.57 s (  6.14 ms per new token)
[mps] model.generate, 1 prompt, greedy, 256 tokens  KV cache:   1.56 s (  6.10 ms per new token)
[mps] model.generate, 1 prompt, greedy, 256 tokens  speed-up 1.0x; same tokens: True
[mps] PPO sample_batch, 8 prompts, ppo_config  no cache:   7.24 s (  5.68 ms per new token)
[mps] PPO sample_batch, 8 prompts, ppo_config  KV cache:   2.91 s (  2.28 ms per new token)
[mps] PPO sample_batch, 8 prompts, ppo_config  speed-up 2.5x; same tokens: False
```

Four lessons, all from your own model. **On the CPU the cache wins big:** 4.8x for one greedy story, 10.7x for the PPO batch, because the CPU's time goes into arithmetic, and the uncached batch redoes the whole growing sequence for 8 rows at every step (and runs the 50,257-wide output layer on every position). **On the Apple GPU, one small story gains nothing:** at batch 1 the 30M-parameter model is so small that each step's time is mostly the fixed cost of launching GPU kernels, not the arithmetic the cache saves. Batch the work and the saving shows: 2.5x for the PPO batch. **The tokens are identical in float32 on the CPU**, and greedy decoding agreed on the GPU too; the sampled PPO batch on the GPU under bf16 autocast did not, because the two paths round differently and a near-tie flipped (see Troubleshooting). **The absolute numbers vary** with what else the machine is doing: these were measured while other jobs shared the CPU, so time it on your own machine. For the RL chapters, the PPO line is the one that matters: with `"use_kv_cache": true`, a 256-token rollout of 8 prompts took 2.9 s instead of 7.2 s on the Apple GPU.

### Streaming past the context with attention sinks

[`streaming.py`](code/kv_cache/streaming.py) loads your model with a shortened `context_length` (half the training block: 256 for small, 64 for tiny), reads twice that many tokens of the validation split (several real stories), and measures the loss on the tokens past the context three ways: the model seeing everything (the reference), re-reading the last `context_length` tokens at every step (what `generate` does), and streaming one token at a time with `num_sink_tokens` = 1 and 4.

```bash
.venv/bin/python tutorial/code/kv_cache/streaming.py --size "$SIZE" --device cpu
```

```text
[cpu] context 256, stream of 512 tokens; loss on the 256 tokens past the context (sliding_window 128)
  full view  loss 3.0189
  re-read    loss 3.0240
  sinks 1    loss 3.0219   cache entries per layer at the end: [129, 129, 129, 129, 129, 256]
  sinks 4    loss 3.0235   cache entries per layer at the end: [132, 132, 132, 132, 132, 256]
```

The caches stay bounded: each sliding layer holds its 128-token window plus the sinks, the global layer holds `context_length` = 256 entries (4 sinks + 252 recent with `S = 4`), however long the stream runs. And on this model streaming costs nothing measurable: all four losses are within 0.006 nats of each other. That is partly TinyStories: a story is about 224 tokens, so a 256-token window already holds most of the current story, and the stories before it say little about the next word. Re-reading is exact but costs a forward pass over 256 tokens per new token; streaming costs one token's worth. Note that this repository keeps each key at the absolute position it was written at (the module docstring explains why), so the distance from a query to the sinks keeps growing; StreamingLLM proper re-numbers positions inside the cache, which needs un-rotated keys.

### The `use_kv_cache` switch for PPO, GRPO and evaluation

The later chapters sample through the configs of your preset. See the switch and what `sampling_settings` passes to every rollout:

```bash
grep -n '"use_kv_cache"' "config/sizes/$SIZE/ppo_config.json" "config/sizes/$SIZE/grpo_config.json" "config/sizes/$SIZE/eval_config.json"
.venv/bin/python -c "from alignment.rl.rollout import sampling_settings; from core.config import load_json_config; print(sampling_settings(load_json_config('config/sizes/$SIZE/ppo_config.json')))"
```

```text
config/sizes/small/ppo_config.json:33:  "use_kv_cache": false,
config/sizes/small/grpo_config.json:29:  "use_kv_cache": false,
config/sizes/small/eval_config.json:17:  "use_kv_cache": false
{'max_new_tokens': 256, 'temperature': 1.0, 'top_k': 50, 'top_p': None, 'use_kv_cache': False}
```

To sample with the cache in Chapters 10 to 12, change `false` to `true` in those files, or in a copy you pass with `--config` (Chapter 10 shows a helper that writes such a copy). The generated tokens stay the same up to float rounding of near-ties, as the speed measurement above checked; only the time per step changes, which the PPO and GRPO logs record as `gen_seconds` and `gen_tokens_per_s`.

## Experiments

**Stream four contexts instead of two.** Positions past the training block (512) now appear in the global layer when streaming, because keys keep their absolute positions:

```bash
.venv/bin/python tutorial/code/kv_cache/streaming.py --size "$SIZE" --device cpu --stream 4
```

```text
[cpu] context 256, stream of 1024 tokens; loss on the 768 tokens past the context (sliding_window 128)
  full view  loss 2.4014
  re-read    loss 2.4007
  sinks 1    loss 2.4010   cache entries per layer at the end: [129, 129, 129, 129, 129, 256]
  sinks 4    loss 2.4041   cache entries per layer at the end: [132, 132, 132, 132, 132, 256]
```

The caches are exactly as large as before (bounded memory), and the losses still agree to within 0.004 nats. Even the "full view" handles 1,024 tokens fine although training used 512-token blocks: the sliding layers never see more than 128 tokens back, and only the single global layer meets the new distances.

**The full model's speed on your machine.** [`time_generate.py`](code/generation/time_generate.py) builds the full 270M configuration with random bf16 weights, as the notebook does, and times `model.generate` for 200 and 400 new tokens without and with the cache:

<!-- skip-check: builds the full 270M model and generates 2,000 tokens each way; many minutes on a CPU -->
```bash
.venv/bin/python tutorial/code/generation/time_generate.py --size full --device "$DEVICE"
```

```text
mps no cache: 200 new tokens in 3.1 s (15.7 ms per token on average)
mps no cache: 400 new tokens in 10.0 s (25.0 ms per token on average)
mps no cache: 400 new tokens in 8.8 s (22.1 ms per token on average)
mps KV cache: 200 new tokens in 2.4 s (12.2 ms per token on average)
mps KV cache: 400 new tokens in 5.0 s (12.5 ms per token on average)
mps KV cache: 400 new tokens in 5.1 s (12.8 ms per token on average)
```

Without the cache, the time per token grows with the length: 15.7 ms per token for 200 tokens, 22 to 25 ms for 400, because every step re-runs a longer sequence (the first 400-token run also pays for the Apple GPU preparing kernels for sequence lengths it has not met yet; the second run is the steady state). With the cache it stays flat at about 12.5 ms per token, so 400 tokens take 5 s instead of 9 to 10 s. At batch 1 the 270M model is, like the small one, limited mostly by per-kernel overhead on this GPU, so the cache "only" halves the time at these lengths; the saving grows with the length, the batch size, and on the CPU, as `speed.py` showed. Timings on a shared machine vary: an earlier run of the same command while another training job used the GPU took two to three times as long.

## Exercises

1. Why can the cache store keys after RoPE, but a cache that re-numbers positions (like StreamingLLM proper) cannot?
2. The small model's sliding layers hold slots 80..207 after 208 tokens. Which slots does a sliding layer hold after 1,000 tokens, and which does the global layer hold?
3. Compute, without running anything, the bf16 KV cache of the full model for a PPO step of 8 sequences of 384 prompt + 256 response tokens, and the same without the rolling buffer.
4. Why does `forward_step` have a `last_only` flag, and why does it matter more for this repository's models than for large production models?
5. The alignment sampler right-pads prompts without a cache and left-pads them with one. Why the difference?

<details><summary>Answer</summary>

1. RoPE rotates a key by its absolute position, and the dot product of a rotated query and a rotated key depends only on their distance. As long as a token keeps its position, its rotated key never changes, so it can be stored rotated. If the cache re-numbers positions (after evicting tokens, StreamingLLM gives the kept tokens consecutive positions), every kept key needs a new rotation, so the cache must hold un-rotated keys and rotate them at every step.
2. With window 128, the last 128 slots: 872 to 999. The global layer holds all 1,000, slots 0 to 999 (the small preset's context is 1,024, so this is still inside it).
3. 640 tokens per sequence. Sliding: 15 layers x 512 tokens x 1 KiB = 7.5 MiB; global: 3 x 640 x 1 KiB = 1.875 MiB; total 9.375 MiB per sequence, 75 MiB for 8. Without the rolling buffer: 18 x 640 x 1 KiB = 11.25 MiB per sequence, 90 MiB for 8. (`kv_cache_bytes(cfg, 8, 640, bytes_per_value=2)` gives the same.) Either way it is small next to the 329 MB of bf16 weights; at these lengths the cache saves compute, not memory.
4. Generation needs only the last position's logits, and the output head multiplies each position by a `(vocab_size, emb_dim)` matrix: 50,257 x 256 for the small preset, about 13M multiply-adds per position, more than the 6 transformer blocks together. `last_only=True` applies it once per row instead of once per position during the prefill. In a large model the blocks dominate and the head is a smaller share.
5. Without a cache, each step runs the whole sequence, and right-padding keeps every row's real tokens at positions 0, 1, 2, ... with the padding to the right, where causal attention never looks. With a cache, every step appends one token per row in the same column, so the rows must end in the same column: left-padding lines up their ends, and the per-row `offsets` shift RoPE positions so each row's first real token is still position 0.

</details>

## Troubleshooting

- **`ValueError: 1020 cached + 8 new tokens exceed context_length 1024 (use num_sink_tokens to stream past it)`.** `forward_step` without sinks refuses to go past the context. Use `generate(..., use_cache=True)`, which falls back to re-reading the last `context_length` tokens, or stream with `num_sink_tokens > 0`.
- **`num_sink_tokens needs use_cache=True`.** Sinks only exist in the cache; pass both.
- **`attention sinks need unpadded rows (all offsets 0)`.** Sinks are the first slots, so they would be padding in a left-padded row; stream one prompt at a time, or several of the same length.
- **`use_kv_cache must be true or false, got 'yes'`.** JSON booleans are lower-case and unquoted: `"use_kv_cache": true`.
- **Cached and uncached text differ on a GPU.** In bf16 autocast the two paths add the same numbers in a different order; when two tokens are almost tied, the rounding can pick the other one, and from there the texts diverge. On the CPU in float32 they agree, as the tests and `inspect_cache.py` show. This is expected and harmless.
- **No speed-up for very short generations.** With a handful of new tokens there is little to reuse, and on the Apple GPU each new tensor shape costs some setup time; the warm-up in `speed.py` excludes that.

## On your hardware

**Mac (Apple GPU).** The measurements above are from an M4 Max. The cache helps on both the CPU and `mps`; for the alignment stages on a Mac, setting `"use_kv_cache": true` is the single largest saving in step time. Apple GPU timings vary from run to run (other GPU work, kernel preparation for new shapes); compare averages, not single runs.

**Linux, NVIDIA DGX GB10.** Nothing here is Mac-specific: the cache is plain PyTorch. Use the memory arithmetic to size batches: for the full model in bf16, 1 KiB per token per layer, so 9 to 10.5 MiB per sequence up to 1,024 tokens and 103.5 MiB at the full 32,768-token context; a PPO batch of 8 x 640 tokens needs 75 MiB. Watch `nvidia-smi` while a PPO run samples to see the real footprint (weights, activations of the update, the cache, and PyTorch's allocator reserve). These numbers were not measured on NVIDIA hardware here; time `speed.py` and `time_generate.py --size full` yourself.

**Linux, RTX 4090 (24 GB).** The same arithmetic applies: even 64 sequences at the full 32k context would need 64 x 103.5 MiB = 6.5 GiB of cache, which fits next to the 329 MB of weights. Without the rolling buffer and with 4 key/value heads it would be 64 x 2.25 GiB = 144 GiB, far beyond the card; those two design choices are what make long contexts practical on consumer GPUs.

## Recap

- Without a cache each step re-runs the whole sequence; with one, the prompt is run once (prefill) and each new token costs one token's forward pass plus one attention row.
- `block/kv_cache.py` caches keys after QK-norm and RoPE, with the single key/value head of multi-query attention; caches are immutable, `append` returns a new one.
- Sliding-window layers keep a rolling buffer of `sliding_window` entries; only the global layers grow, so the full model's cache is 103.5 MiB per sequence at 32k tokens instead of 576 MiB (or 2.3 GiB with 4 key/value heads).
- `Gemma3Model.new_cache` and `forward_step` give the same logits as `forward` (to 1.6e-5 in float32); `generate(use_cache=True)` gives the same tokens, faster.
- `num_sink_tokens > 0` streams past the context with bounded memory; on the small model it costs no measurable loss.
- `"use_kv_cache": true` in the PPO, GRPO and evaluation configs switches their sampling to the cache.

Next: [Chapter 7 — Mixture of Experts](07-mixture-of-experts.md).
