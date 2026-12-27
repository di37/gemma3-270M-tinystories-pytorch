# Chapter 2 — The Gemma 3 architecture

> You will read every layer of `Gemma3Model`, from token ids to logits, prove with a script that its attention is Chapter 1's hand-built attention plus three refinements, and draw the attention maps of your model.

**Time:** ~50 min reading, ~5 min running.  **Needs:** Chapter 1 (its `handmade.py` functions, which a script here imports). No earlier training outputs: this chapter works on randomly initialised models, and shows the pre-trained model of Chapter 4 when it exists.

## Why this matters

Every later stage trains or samples this one network. Pre-training fits its weights, SFT fine-tunes them, the reward model reuses it as a backbone with a score head, and PPO and GRPO sample from it thousands of times. When a loss curve looks odd or sampling is slow, the reason is usually in this chapter: how attention is masked, how positions are encoded, how many parameters sit in the embeddings, and how generation feeds tokens back in. Chapter 1 gave you the essential transformer; here you see exactly what Gemma 3 adds to it, and a script checks the claim number by number.

## The idea

[`architecture/gemma3.py`](../architecture/gemma3.py) (`Gemma3Model`) follows the recipe of Chapter 1 (embed, then blocks of attention and feed-forward on a residual stream, then a final norm and an output layer) with a few choices of its own. It exposes the path in two public steps: `hidden_states(input_ids)` runs everything up to and including the final norm, and `logits(hidden)` applies the output head; `forward` is `logits(hidden_states(x))` plus an optional loss.

**Figure:** The path of one batch through Gemma3Model with the full 270M shape (the small preset has 6 layers of width 256)

```mermaid
flowchart TD
    ids["token ids (B, T)"]
    subgraph hs["hidden_states(input_ids)"]
        emb["tok_emb, then multiply by sqrt(640) = 25.3"]
        x["x (B, T, 640)"]
        blocks["18 x TransformerBlock: layers 1-5 sliding, 6 global, 7-11 sliding, 12 global, 13-17 sliding, 18 global"]
        norm["final_norm (RMSNorm)"]
    end
    subgraph lg["logits(hidden)"]
        head["out_head (Linear 640 → 50,257)"]
    end
    logits["logits (B, T, 50257)"]
    ids --> emb --> x --> blocks --> norm --> head --> logits
```

Inside each block the residual stream passes through the two sub-layers of Chapter 1, but each is wrapped in a norm before **and** after (the "sandwich"):

**Figure:** One Gemma 3 TransformerBlock: four RMSNorms around attention and the GeGLU feed-forward

```mermaid
flowchart TD
    x0(["x"]) --> n1["input_layernorm"] --> att["grouped-query attention"] --> n2["post_attention_layernorm"] --> add1(("+"))
    x0 -->|"residual"| add1
    add1 --> n3["pre_feedforward_layernorm"] --> ff["GeGLU feed-forward"] --> n4["post_feedforward_layernorm"] --> add2(("+"))
    add1 -->|"residual"| add2
    add2 --> x2(["x"])
```

Compared with the block you built in Chapter 1, Gemma 3 changes five things:

1. **RMSNorm with a `1 + w` gain**, computed in float32, and two extra norms per block (post-attention and post-feed-forward).
2. **RoPE** instead of added position vectors: queries and keys are rotated by an angle proportional to their position, with two different bases for local and global layers.
3. **QK-norm:** an RMSNorm over every query and key head before the scores.
4. **A score scale set by `query_pre_attn_scalar`**, not necessarily `1/sqrt(head_dim)`.
5. **Sliding-window attention** in five of every six layers: those layers see only the last `sliding_window` positions.

The shape comes from the model config. The full model's is [`config/model_config.json`](../config/model_config.json) (identical to `config/sizes/full/model_config.json`); the presets shrink it.

**Table:** The model config of the full 270M shape and of the small preset

| Key | Full | Small | Meaning |
|---|---|---|---|
| `vocab_size` | 50,257 | 50,257 | GPT-2 tokenizer (Gemma's own has 262,144 tokens) |
| `emb_dim` | 640 | 256 | width of the residual stream |
| `n_layers` | 18 | 6 | transformer blocks |
| `n_heads`, `head_dim` | 4, 256 | 4, 64 | query heads and their width (4 x 256 = 1,024, wider than 640) |
| `n_kv_groups` | 1 | 1 | one key/value head shared by all query heads (multi-query attention) |
| `hidden_dim` | 2,048 | 768 | feed-forward width |
| `sliding_window` | 512 | 128 | how far back a local layer can look |
| `rope_local_base`, `rope_base` | 10,000, 1,000,000 | the same | RoPE bases for local and global layers |
| `context_length` | 32,768 | 1,024 | size of the precomputed RoPE tables |
| `query_pre_attn_scalar` | 256 | 64 | attention scores are scaled by `1/sqrt` of this |

## Code tour

### Token embedding and the sqrt(emb_dim) scale

```python
def _embed(self, input_ids):
    return self.tok_emb(input_ids) * (self.cfg["emb_dim"] ** 0.5)
```

`nn.Embedding` is the lookup table of Chapter 1. Gemma multiplies the result by sqrt(640) = 25.3, as the original transformer did. PyTorch initialises embedding rows from a standard normal, so after the scale each vector has an RMS of about 25. The first RMSNorm of every block rescales its input anyway, so the scale mainly sets how large the embedding is compared with what the blocks add to the residual stream. There is no position vector: position enters only through RoPE inside attention.

### RMSNorm, computed in float32

[`block/rms_norm.py`](../block/rms_norm.py) (`RMSNorm`) is Chapter 1's `rms_norm` with two Gemma details:

```python
# Gemma3 stores zero-centered weights and uses (1 + weight) during forward
self.scale = nn.Parameter(torch.zeros(emb_dim))
...
# Match HF Gemma3: compute norm in float32, then scale by (1 + w)
input_dtype = x.dtype
x_f = x.float()
var = x_f.pow(2).mean(dim=-1, keepdim=True)
x_norm = x_f * torch.rsqrt(var + self.eps)
out = x_norm * (1.0 + self.scale.float())
```

The stored weight `w` starts at zero and is applied as `1 + w`, so a fresh norm is exactly "rescale to RMS 1". The arithmetic runs in float32 even when autocast feeds it bfloat16, because a mean of squares over 640 channels loses precision in bfloat16; the result is cast back to the input dtype.

### RoPE with two bases

Chapter 1 showed that a sinusoidal encoding at position `p + k` is a rotation of the one at `p`. Rotary position embeddings (RoPE) apply that rotation to the queries and keys themselves: pairs of channels are rotated by an angle proportional to the position. Because both the query and the key are rotated, their dot product depends only on the difference of their positions. [`block/rope.py`](../block/rope.py) (`compute_rope_params`) builds cosine and sine tables once:

```python
inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))
positions = torch.arange(context_length, dtype=dtype)
angles = positions[:, None] * inv_freq[None, :]  # Shape: (context_length, head_dim // 2)
angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)
```

Pair `i` turns by `inv_freq[i]` radians per position: the first pair 1 radian per token (fine, near positions), the last very slowly (coarse, far positions). `apply_rope` uses the rotate-half layout, where channel `i` is paired with channel `i + head_dim/2`:

```python
x1 = x[..., : head_dim // 2]  # First half
x2 = x[..., head_dim // 2 :]  # Second half
rotated = torch.cat((-x2, x1), dim=-1)
x_rotated = (x * cos) + (rotated * sin)
```

For each pair this is the 2D rotation (x1, x2) → (x1 cos - x2 sin, x2 cos + x1 sin). `Gemma3Model.__init__` builds two sets of tables: base 10,000 for sliding (local) layers and base 1,000,000 for global layers. A larger base makes every pair turn more slowly, so global layers can tell apart positions that are very far apart. The tables are non-persistent buffers: they move with `.to(device)` but are not saved in checkpoints.

### Attention: grouped-query, QK-norm and the query scalar

[`block/attention.py`](../block/attention.py) (`GroupedQueryAttention`) is Chapter 1's `multi_head_attention` with `n_kv_heads = num_kv_groups`. With `n_kv_groups = 1` every query head reads the same single key and value head (multi-query attention). The projections show it: queries map 640 to 4 x 256 = 1,024 numbers, keys and values map 640 to 1 x 256:

```python
self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
```

The forward pass, in order: project and split into heads (`_project`); **QK-norm**, an RMSNorm over the channels of every query and key head, which keeps the scores from growing without bound during training; RoPE on queries and keys; then `_attend`:

```python
keys = keys.repeat_interleave(self.group_size, dim=1)
values = values.repeat_interleave(self.group_size, dim=1)
queries = queries * self.scaling
attn_scores = queries @ keys.transpose(2, 3)
attn_scores = attn_scores.masked_fill(mask, -torch.inf)
attn_weights = torch.softmax(attn_scores, dim=-1)
context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
return self.out_proj(context)
```

Line for line this is Chapter 1's attention: copy the shared key/value head to every query head, scale, score, mask with minus infinity, softmax, weight the values, concatenate the heads, project. `self.scaling` is `query_pre_attn_scalar ** -0.5` = 1/16 in the full model; here it equals `1/sqrt(head_dim)` because both are 256, but Gemma keeps them as separate settings. The attention is written out by hand (no fused `scaled_dot_product_attention`), so every intermediate can be inspected, which `analysis/attention.py` uses for the heatmaps below.

### Local and global masks

`Gemma3Model._create_masks` builds two boolean masks per forward pass, `True` meaning "blocked", the convention of Chapter 1's `causal_mask`:

- `mask_global = torch.triu(ones, diagonal=1)` blocks the future (column j > row i): the causal mask.
- `far_past = torch.triu(ones, diagonal=sliding_window).T` blocks keys `sliding_window` or more positions back.
- `mask_local = mask_global | far_past`: a sliding layer sees only the last `sliding_window` positions, itself included.

### The 5:1 layer pattern

`layer_types` lists one entry per layer: five `sliding_attention` layers, then one `full_attention`, repeated (layers 6, 12 and 18 of the full model are global; the small preset is one such group of six). Sliding layers are cheap at long context because each query attends to at most `sliding_window` keys, and their KV cache can be capped at that size (Chapter 6). The global layers carry information across the whole sequence. Each block picks its mask and RoPE table in `TransformerBlock.forward`:

```python
if self.attn_type == "sliding_attention":
    attn_mask = mask_local
    cos = cos_local
    sin = sin_local
else:
    attn_mask = mask_global
    cos = cos_global
    sin = sin_global
```

### Sandwich norms in TransformerBlock

[`block/transformer.py`](../block/transformer.py) (`TransformerBlock`) has four RMSNorms. `input_layernorm` and `pre_feedforward_layernorm` are the pre-norms of Chapter 1's block. Gemma adds `post_attention_layernorm` and `post_feedforward_layernorm` on each sub-layer's output before it is added to the residual stream, so the size of each contribution is set by that norm's learned gain rather than by whatever the sub-layer happened to output:

```python
x_attn = self.post_attention_layernorm(x_attn)
x = shortcut + x_attn
shortcut = x
x_ffn = self.pre_feedforward_layernorm(x)
x_ffn = self.ff(x_ffn)
x_ffn = self.post_feedforward_layernorm(x_ffn)
x = shortcut + x_ffn
```

### GeGLU feed-forward

[`block/feedforward.py`](../block/feedforward.py) (`FeedForward`) is Chapter 1's `gated_feed_forward` with the tanh GELU:

```python
x = nn.functional.gelu(x_fc1, approximate="tanh") * x_fc2
return self.fc3(x)
```

`fc1` (the gate) and `fc2` (the up projection) both widen 640 to 2,048; `fc3` narrows back to 640. In the full model this holds 43% of all parameters.

### Final norm, the untied output head, `hidden_states` and `logits`

```python
def hidden_states(self, input_ids):
    _, seq_len = input_ids.shape
    x = self._embed(input_ids)
    mask_global, mask_local = self._create_masks(seq_len, x.device)
    for block in self.blocks:
        x = block(x, mask_global=mask_global, mask_local=mask_local, cos_global=self.cos_global,
                  sin_global=self.sin_global, cos_local=self.cos_local, sin_local=self.sin_local)
    return self.final_norm(x)

def logits(self, hidden):
    return self.out_head(hidden.to(self.cfg["dtype"]))
```

`out_head` is a `Linear(640, 50257, bias=False)` with its own weights. Official Gemma ties it to `tok_emb` (one matrix for both); this implementation keeps them untied, which costs a second 32.2M-parameter matrix. `forward` returns the logits and, with targets, the mean cross-entropy over all positions. The split exists so later stages can reuse the trunk: the reward model (Chapter 9) and the PPO value head (Chapter 10) read `hidden_states` and put their own small head on top.

### generate()

`Gemma3Model.generate` samples one token at a time and appends it:

```python
for _ in range(max_new_tokens):
    if use_cache:
        logits, cache = self._cached_next_logits(idx, cache, num_sink_tokens)
    else:
        idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
        logits, _ = self(idx_cond)  # targets=None by default
    idx_next = sample_next(logits[:, -1, :], temperature, top_k, top_p=top_p).unsqueeze(1)
    idx = torch.cat((idx, idx_next), dim=1)
    if eos_id is not None:
        finished = finished | (idx_next.squeeze(1) == eos_id)
        if bool(finished.all()):
            break
return idx
```

`sample_next` in [`core/sampling.py`](../core/sampling.py) applies, in order, the temperature (`0` means greedy: the argmax), top-k (keep the k most likely tokens) and top-p (nucleus sampling: keep the smallest set of most likely tokens whose probability reaches p); Chapter 5 is about these choices. With `eos_id` set, the loop stops once every row has produced that id. By default (`use_cache=False`) every step re-runs the whole sequence. `use_cache=True` runs the prompt once and then feeds only the newest token through `forward_step`, reusing the keys and values of earlier tokens from a KV cache; the tokens are the same. How the cache works, and how much it saves, is Chapter 6.

## Run it

Run every command from the repository root. The setup block:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** This chapter needs no earlier training outputs: pre-training is Chapter 4, and it needs the token files of Chapter 3. Everything below works on randomly initialised models. If you already have a pre-trained model in `runs/tutorial/$SIZE/pretrain/` (with `SIZE=small` the tutorial's own chain run left one there, and you will have one after Chapter 4), step 8 also draws its attention maps. The outputs below are from `SIZE=small` and `DEVICE=cpu` unless a line says otherwise.

**1. Count the parameters.** `count_params.py` builds the model on the `meta` device, which creates tensors with shapes but no memory, so even the full model is instant. First the full 270M shape, then your preset:

```bash
.venv/bin/python tutorial/code/architecture/count_params.py --size full
.venv/bin/python tutorial/code/architecture/count_params.py --size "$SIZE"
```

```
tok_emb                    32,164,480   19.5%
out_head                   32,164,480   19.5%
attention projections      29,491,200   17.9%
feed-forward               70,778,880   43.0%
RMSNorm scales                 55,936    0.0%
total                     164,654,976
tok_emb                    12,865,792   42.5%
out_head                   12,865,792   42.5%
attention projections         983,040    3.2%
feed-forward                3,538,944   11.7%
RMSNorm scales                  7,168    0.0%
total                      30,260,736
```

The full model you train has 164.7M parameters. The "270M" name comes from Google's model: its 262,144-token vocabulary needs 262,144 x 640 = 167,772,160 embedding parameters (shared with the output layer), plus the same 100,326,016 in the 18 blocks and final norm, about 268M in all. With GPT-2's 50,257 tokens the embedding shrinks to 32.2M, and untying adds a second copy for `out_head`. In the small preset the two vocabulary matrices are 85% of the model: a 50,257-word vocabulary is expensive at any width.

**2. The weights of one block** of your preset:

```bash
.venv/bin/python tutorial/code/architecture/block_shapes.py --size "$SIZE"
```

```
att.W_query.weight                   (256, 256)
att.W_key.weight                     (64, 256)
att.W_value.weight                   (64, 256)
att.out_proj.weight                  (256, 256)
att.q_norm.scale                     (64,)
att.k_norm.scale                     (64,)
ff.fc1.weight                        (768, 256)
ff.fc2.weight                        (768, 256)
ff.fc3.weight                        (256, 768)
input_layernorm.scale                (256,)
post_attention_layernorm.scale       (256,)
pre_feedforward_layernorm.scale      (256,)
post_feedforward_layernorm.scale     (256,)
```

`nn.Linear` stores its weight as `(out, in)`, the transpose of Chapter 1's `(d_in, d_out)` convention. These are exactly the matrices of Chapter 1's `one_block.py` (queries 256 x 256, one key/value head of 64, a 768-wide gated MLP) plus the four sandwich norms and the two QK-norms.

**3. Check against Chapter 1.** [`check_against_foundations.py`](code/architecture/check_against_foundations.py) builds your preset's model with random weights (seed 0; the RMSNorm gains, which start at zero, are set to small random values so the `1 + w` gain is really tested) and feeds the same weights to the hand-built functions of `tutorial/code/foundations/handmade.py`. For Gemma's three attention refinements it passes a `qk_transform` that applies QK-norm and RoPE (written out in the script, not imported), and the model's own scale. The input is `sliding_window + 16` positions long, so the window really blocks keys:

```bash
.venv/bin/python tutorial/code/architecture/check_against_foundations.py --size "$SIZE" --device "$DEVICE"
```

```
preset small: 6 layers, emb_dim 256, 4 query heads, 1 key/value head(s), window 128
input: 2 sequences x 144 positions of random hidden states
RMSNorm (input_layernorm of block 0)                 max diff 4.8e-07  match
attention, layer 0 (sliding_attention)               max diff 2.7e-07  match
  same, without QK-norm, RoPE and Gemma's scale      max diff 4.3e-01  DIFFERENT
  same, with a plain causal mask (no window)         max diff 8.5e-02  DIFFERENT
attention, layer 5 (full_attention)                  max diff 3.0e-07  match
  same, without QK-norm, RoPE and Gemma's scale      max diff 3.9e-01  DIFFERENT
GeGLU feed-forward (block 0)                         max diff 1.2e-07  match
whole block 0 (sliding_attention)                    max diff 8.6e-06  match
whole block 5 (full_attention)                       max diff 6.7e-06  match
parameters of one Gemma block: 754,816 (1,152 of them RMSNorm gains)
```

Every "match" line differs by less than 1e-5, the size of float32 rounding: Gemma's attention **is** Chapter 1's `multi_head_attention` (with one shared key/value head) once QK-norm, RoPE, its scale and, on sliding layers, the window mask are added. The "DIFFERENT" lines show that each refinement changes the result: without them the outputs are off by about 0.4, and a sliding layer with a plain causal mask is off by 0.085. The whole blocks, sandwich norms included, match too. One Gemma block of the small preset has 754,816 parameters, 640 more than the 754,176 of Chapter 1's block: two extra norms of 256 and the two QK-norms of 64.

**4. A forward pass of the full model** with random weights, float32 storage and, on a GPU, bfloat16 autocast, as pre-training runs it:

```bash
.venv/bin/python tutorial/code/architecture/forward_pass.py --device "$DEVICE"
```

On the CPU, and then on the Mac's GPU (`DEVICE=auto`):

```
device cpu | weights dtype: torch.float32 | hidden: (2, 512, 640) | logits: (2, 512, 50257) torch.float32
loss at init: 10.98   (uniform guess would be ln(50257) = 10.82)
device mps | weights dtype: torch.float32 | hidden: (2, 512, 640) | logits: (2, 512, 50257) torch.bfloat16
loss at init: 10.99   (uniform guess would be ln(50257) = 10.82)
```

`hidden_states` returns 640 numbers per position; `logits` turns them into 50,257. An untrained model is close to a uniform guess over the vocabulary, which is where Chapter 4's pre-training starts. On the GPU the weights stay float32 while autocast produces bfloat16 logits; on the CPU nothing is autocast.

**5. Print the masks, and try generate()** on a toy model (100-token vocabulary, width 32, window 4; [`toy_model.py`](code/architecture/toy_model.py)):

```bash
.venv/bin/python tutorial/code/architecture/masks_and_generate.py
```

```
mask_global (1 = blocked)
 tensor([[0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
mask_local  (1 = blocked)
 tensor([[0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.int32)
tokens each row may see, local: [1, 2, 3, 4, 4, 4, 4, 4]
generate, T=1.0:           [[1, 2, 3, 48, 80, 50, 90, 44]]
generate, T=0 (greedy):    [[1, 2, 3, 61, 94, 43, 32, 91]]
generate, T=0, eos_id=94:  [[1, 2, 3, 61, 94]]
alignment batched, T=0:    [[61, 94, 43, 32, 91]]
```

The global mask is Chapter 1's causal triangle; from row 4 on, a local row sees exactly 4 positions. `temperature=0` is greedy, so it always gives the same tokens (61, 94, ...). With `eos_id` set to the second greedy token (94, standing in for `<|endoftext|>` in this toy vocabulary), generation stops right after producing it. The alignment stages' batched sampler ([`alignment/rl/sampling.py`](../alignment/rl/sampling.py)), given the same greedy setting, returns the same five new tokens without the prompt; it pads prompts of different lengths and stops each row at end-of-text on its own.

**6. top-p and the cache switch.** On your preset's random model: seeded sampling with and without `top_p`, the size of a nucleus, and greedy decoding with and without `use_cache`:

```bash
.venv/bin/python tutorial/code/architecture/generate_options.py --size "$SIZE" --device "$DEVICE"
```

```
sampled, top_p=None: first 8 new ids [9247, 39832, 11294, 11120, 41802, 37122, 35219, 32800]
sampled, top_p=0.5: first 8 new ids [9247, 23469, 22082, 28338, 41214, 10033, 10637, 36695]
next-token distribution of the random model: top_p=0.5 keeps 14191 of 50257 tokens
greedy, 40 new tokens: first 8 [16740, 42290, 48644, 41725, 14986, 6053, 664, 44291]; identical with use_cache=True: True
```

An untrained model's next-token distribution is nearly flat, so even half of the probability mass is spread over 14,191 tokens; after pre-training the same nucleus holds a handful (Chapter 5). The cached and uncached greedy runs produce identical tokens.

**7. Attention heatmaps of an untrained model.** [`visualize_attention.py`](../visualize_attention.py) draws, for any checkpoint and prompt, one heatmap per head for every layer (`layerNN_<type>.png`) and a comparison of the first local and first global layer with every layer's mean attention distance (`local_vs_global.png`). It reads the weights without changing the model code: forward hooks record each attention layer's input, and [`analysis/attention.py`](../analysis/attention.py) recomputes the weights with the layer's own projections, norms and RoPE tables. Save a random model of your preset in the pre-training checkpoint format, then draw its maps:

```bash
PROMPT="Once upon a time, there was a little dog named Max. Max loved to play in the park with his best friend, a cat named Lily. One day, they found a big red ball."
.venv/bin/python tutorial/code/architecture/random_init.py --size "$SIZE"
.venv/bin/python visualize_attention.py --checkpoint "runs/tutorial/$SIZE/architecture/random_init.pt" \
    --model_config "config/sizes/$SIZE/model_config.json" --out_dir "runs/tutorial/$SIZE/architecture/attention_random" \
    --prompt "$PROMPT" --device "$DEVICE"
```

```
wrote runs/tutorial/small/architecture/random_init.pt: 30,260,736 parameters, seed 123, untrained
[runtime] device=cpu dtype=float32 (weights float32)
[checkpoint] runs/tutorial/small/architecture/random_init.pt: pre-trained weights (02), 30,260,736 parameters
[attention] 40 tokens, 6 layers; wrote 7 PNGs to runs/tutorial/small/architecture/attention_random
layer  type               mean distance (tokens)
    0  sliding_attention      9.97
    1  sliding_attention      9.91
    2  sliding_attention      9.88
    3  sliding_attention      9.76
    4  sliding_attention      9.85
    5  full_attention         9.67
```

The `[checkpoint]` line names the file format (a bare state dict, as pre-training writes), not how the weights were made. The mean attention distance is how many tokens back a layer looks on average. If every query spread its attention evenly over all the keys it may see, query `i` would look `i/2` tokens back on average, and over 40 positions that is 39/4 = 9.75 tokens: the untrained layers are close to uniform. Open `runs/tutorial/$SIZE/architecture/attention_random/layer00_sliding_attention.png`: every head shows a lower triangle (the causal mask) of faint, scattered weights with no structure, the first rows darker only because early queries have few keys to share their weight among. With `SIZE=tiny` the window is 32, shorter than the 40-token prompt, so the tiny model's sliding layer looks back less far (9.26) and its heatmap has a blank corner at the bottom left.

**8. The same maps after pre-training.** This block draws the maps of your pre-trained model if it exists, and otherwise tells you to come back after Chapter 4:

```bash
if [ -f "runs/tutorial/$SIZE/pretrain/best_model_params.pt" ]; then
    .venv/bin/python visualize_attention.py --checkpoint "runs/tutorial/$SIZE/pretrain/best_model_params.pt" \
        --model_config "config/sizes/$SIZE/model_config.json" --out_dir "runs/tutorial/$SIZE/architecture/attention_pretrain" \
        --prompt "$PROMPT" --device "$DEVICE"
else
    echo "no pre-trained model in runs/tutorial/$SIZE/pretrain yet: run this block again after Chapter 4"
fi
```

With `SIZE=small`, on the pre-trained model of the tutorial's own chain run (`tutorial/code/rebuild.py --size small`):

```
[runtime] device=cpu dtype=float32 (weights float32)
[checkpoint] runs/tutorial/small/pretrain/best_model_params.pt: pre-trained weights (02), 30,260,736 parameters
[attention] 40 tokens, 6 layers; wrote 7 PNGs to runs/tutorial/small/architecture/attention_pretrain
layer  type               mean distance (tokens)
    0  sliding_attention      9.28
    1  sliding_attention      9.02
    2  sliding_attention      5.98
    3  sliding_attention      5.67
    4  sliding_attention      4.48
    5  full_attention         6.20
```

Training has made the deeper layers look much closer (4.5 to 6 tokens instead of nearly 10). The heatmaps show why. In `layer04_sliding_attention.png` most heads concentrate on a few nearby tokens: a phrase reads back to the verb or noun that governs it ("a big red" all attend strongly to "found"; "his best" to "with"), and some heads attend to the previous token. Several heads park the weight of early queries on the first token, "Once", a common pattern in trained transformers when a head has nothing specific to look at. In `local_vs_global.png` the global layer 5 picks out content words from further back ("dog", "friend"). The window of 128 never bites on a 40-token prompt; the difference between local and global layers here is only their RoPE base. Your own pre-trained model will show similar, not identical, patterns.

## Experiments

These run in seconds on the CPU and use the toy model or the `meta` device.

**1. Causality and the reach of the sliding window, by behaviour.** Change one input token, run the toy model twice, and list the output positions whose logits moved:

```bash
.venv/bin/python tutorial/code/architecture/reach.py
```

```
['sliding_attention']                              change token 0 -> moves [0, 1, 2, 3]
['sliding_attention', 'sliding_attention']         change token 0 -> moves [0, 1, 2, 3, 4, 5, 6]
['full_attention']                                 change token 0 -> moves [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
causality: change token 10 -> moves [10, 11, 12, 13, 14, 15]
```

One sliding layer with window 4 lets token 0 reach 4 positions. Two stacked sliding layers reach 7, because position 6 sees position 3, which already saw position 0. A global layer reaches everything after it. And no position before 10 moves when token 10 changes: the whole model is causal, as Chapter 1's block was.

**2. Does the sliding window matter during pre-training?** Compare the two masks at three lengths, for the full shape and for your preset:

```bash
.venv/bin/python tutorial/code/architecture/window_vs_block.py --size full
.venv/bin/python tutorial/code/architecture/window_vs_block.py --size "$SIZE"
```

```
preset full: sliding_window 512
seq_len 128: local mask == global mask? True; extra blocked pairs in local: 0
seq_len 512: local mask == global mask? True; extra blocked pairs in local: 0
seq_len 640: local mask == global mask? False; extra blocked pairs in local: 8256
RoPE table shape: (32768, 256) x 4 tables
preset small: sliding_window 128
seq_len 128: local mask == global mask? True; extra blocked pairs in local: 0
seq_len 512: local mask == global mask? False; extra blocked pairs in local: 73920
seq_len 640: local mask == global mask? False; extra blocked pairs in local: 131328
RoPE table shape: (1024, 64) x 4 tables
```

In the full model, pre-trained on 512-token blocks, the window of 512 never blocks anything: the farthest key is 511 positions back, so sliding and global layers differ only in their RoPE base; the window starts to bite in SFT and RLHF, where sequences reach about 640 tokens. The small preset's window of 128 does bite at its 512-token training blocks, so its sliding layers really are local.

**3. RMSNorm and RoPE in isolation.** A fresh `RMSNorm(640)` on a bfloat16 input of RMS about 25; a fixed query and key placed at different positions and rotated with RoPE (base 10,000, head_dim 256); and how fast the slowest pair turns at each base:

```bash
.venv/bin/python tutorial/code/architecture/norm_and_rope.py
```

```
dtype in/out: torch.bfloat16 torch.bfloat16 | RMS before: [25.7568, 25.6657, 25.568] | after: [1.0002, 1.0002, 1.0002]
q at  5, k at  3: score -5.3333
q at 45, k at 43: score -5.3333
q at 45, k at  3: score 1.7627
base    10,000: slowest pair turns 1.07e-04 rad/position
base 1,000,000: slowest pair turns 1.11e-06 rad/position
```

The norm brings every vector to RMS 1 and hands back bfloat16. The same query and key two positions apart get the same score at positions 5/3 and 45/43: RoPE encodes relative position. The slowest pair completes a turn every 2π / 1.07e-4 ≈ 58,700 positions with base 10,000, and every ≈ 5.7 million positions with base 1,000,000.

**4. What multi-query attention saves in weights.** Build the full shape with `n_kv_groups` 1 (as shipped) and 4 (one key/value head per query head, ordinary multi-head attention):

```bash
.venv/bin/python tutorial/code/architecture/kv_groups.py
```

```
n_kv_groups=1: attention projections 29,491,200, total 164,654,976
n_kv_groups=4: attention projections 47,185,920, total 182,349,696
```

Sharing one key/value head saves 17.7M weights, and it cuts the per-token KV cache by 4x, which Chapter 6 measures.

**5. Q/K/V histograms in TensorBoard.** Add `--logger tensorboard` to the step 7 command: `visualize_attention.py` then also writes every layer's query, key and value distributions to `runs/tutorial/$SIZE/architecture/attention_random/tensorboard/attention_log`, which `.venv/bin/tensorboard --logdir runs/tutorial/$SIZE/architecture` shows in a browser.

## Exercises

1. How many parameters would the full model have if `out_head` shared its weight with `tok_emb` (tied embeddings)?
2. A stack of five sliding layers with window 512 sits before the first global layer. How far back can information reach by the end of layer 5? Use experiment 1 to find the rule.
3. The attention scale is `query_pre_attn_scalar ** -0.5`. What is it in the full config, and what would it be if you changed `head_dim` to 128 but left `query_pre_attn_scalar` at 256?
4. `Gemma3Model(load_model_config())`, with the config exactly as stored in the JSON file, fails. Why, and what does every script do about it?
5. In step 3, the plain-causal-mask line of a sliding layer says DIFFERENT for the small preset. Would it still differ if the input had only 100 positions? Why?
6. The random model's mean attention distance over 40 tokens was close to 9.75. What would it be for a 100-token prompt, if attention stayed uniform and no window blocked anything?

<details><summary>Answer</summary>

1. 164,654,976 - 32,164,480 = 132,490,496.
2. One sliding layer reaches w positions (itself and w - 1 back); each extra layer adds w - 1 more. Experiment 1 shows 4 and then 7 for w = 4, so L layers reach L(w - 1) + 1 positions: 5 x 511 + 1 = 2,556.
3. 256 ** -0.5 = 1/16 = 0.0625 in both cases. `GroupedQueryAttention.__init__` uses `head_dim ** -0.5` only when `query_pre_attn_scalar` is `None`; with `head_dim` 128 that fallback would be about 0.088.
4. The JSON stores `"dtype": "bfloat16"`, a string, and `nn.Embedding` needs a `torch.dtype`. Every script passes a dtype: `load_model_config(path, dtype=torch.float32)` replaces the entry (pre-training uses the precision mode's weight dtype, float32 by default). In your own code, do the same.
5. No. With 100 positions and a window of 128 the farthest key is 99 positions back, so the window blocks nothing and both masks are equal; that is why the script makes the input `sliding_window + 16` long.
6. Query `i` looks `i/2` back on average; averaged over `i = 0..99` that is 99/4 = 24.75 tokens.

</details>

## Troubleshooting

- **`TypeError: empty(): argument 'dtype' must be torch.dtype, not str`.** You built `Gemma3Model` from a config read without `dtype=`; see Exercise 4.
- **`ModuleNotFoundError: No module named 'foundations'`** from `check_against_foundations.py`. The script imports Chapter 1's `tutorial/code/foundations/handmade.py`; make sure that folder exists in your copy and run the script from its place in `tutorial/code/architecture/`.
- **`checkpoint not found at runs/tutorial/.../random_init.pt`.** Run `random_init.py` with the same `--size` first (step 7).
- **The heatmaps have no token labels.** Labels are drawn only up to 48 tokens; a longer prompt is cut to `--max_tokens` (default 48), and beyond that the axes stay unlabelled.
- **A "DIFFERENT" line on a "match" row of step 3.** Something changed in `block/` or in `handmade.py`; the differences should be around 1e-6. Run `.venv/bin/python -m pytest -q -p no:cacheprovider tests` to find what.

## On your hardware

**Mac (Apple GPU).** Everything here runs in seconds. The full-size forward pass (step 4) is the only heavy step; on the M4 Max it runs on `mps` with bfloat16 autocast. Two architecture facts set the cost of later stages on any machine. First, generation without the cache re-runs the whole sequence for every new token, which is why sampling dominated the RL stages before the cache existed (Chapter 6). Second, the hand-written attention materialises a full `(B, heads, T, T)` score tensor per layer: at T = 512 that is 4 heads x 512² ≈ 1 million scores per layer and sequence, and at the RoPE table's 32,768 positions it would be 4 x 32,768² ≈ 4.3 billion, about 8.6 GB in bfloat16 for one layer of one sequence. Pre-training uses 512, and the alignment stages stay under about 640.

**Linux, NVIDIA DGX GB10.** The same commands take the CUDA path: step 4 prints `device cuda | weights dtype: torch.float32 | ... torch.bfloat16`. With 128 GB of unified memory the full model at any of these lengths fits easily; watch `nvidia-smi` while step 4 runs to see the memory one forward pass needs.

**Linux, NVIDIA RTX 4090.** Same as the DGX: CUDA with bfloat16 autocast. The full model's float32 weights take 164,654,976 x 4 bytes = 0.66 GB, and the logits of step 4 alone are 2 x 512 x 50,257 bfloat16 numbers = 103 MB, both far below the card's 24 GB.

## Recap

- `Gemma3Model` = scaled token embedding → blocks → final RMSNorm (`hidden_states`) → untied `out_head` (`logits`); later stages reuse `hidden_states`.
- A Gemma block is Chapter 1's pre-norm block plus post-norms (four RMSNorms with `1 + w` gains, computed in float32) and a GeGLU feed-forward with the tanh GELU.
- Its attention is Chapter 1's multi-head attention with one shared key/value head plus QK-norm, RoPE and a `query_pre_attn_scalar` scale; `check_against_foundations.py` shows they agree to 1e-6 and that each refinement matters.
- RoPE rotates query/key channel pairs by position; local layers use base 10,000, global layers 1,000,000. Five sliding-window layers alternate with one global layer.
- `generate` samples with temperature, top-k and top-p, can stop at `eos_id`, and with `use_cache=True` produces the same tokens through a KV cache (Chapter 6).
- An untrained model attends almost uniformly; after pre-training, deeper layers focus on a few nearby, related tokens, which `visualize_attention.py` shows for any checkpoint.

Next: [Chapter 3 — Tokenizers and data](03-tokenizers-and-data.md).
