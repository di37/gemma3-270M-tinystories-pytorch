# Chapter 1 — The Gemma 3 architecture

> You will read every layer of `Gemma3Model`, from token ids to logits, and check each design choice with a few lines of code.

**Time:** ~45 min reading, ~5 min running.  **Prerequisite:** [Chapter 0 — Start here](00-start-here.md).

## Why this matters

Every later stage trains or samples this one network. Pre-training fits its weights, SFT fine-tunes them, the reward model reuses it as a backbone with a score head, and PPO and GRPO sample from it thousands of times. When a loss curve looks odd or sampling is slow, the reason is usually in this chapter: how attention is masked, how positions are encoded, how many parameters sit in the embedding, and why generation re-runs the whole sequence for each new token.

## The idea

A decoder-only transformer turns a sequence of token ids into, at every position, a score for every possible next token. Gemma 3 follows that recipe with a few choices of its own. This is the path one batch takes through [`architecture/gemma3.py`](../architecture/gemma3.py) (`Gemma3Model`). The model splits it in two public steps: `hidden_states(input_ids)` runs everything up to and including the final norm, and `logits(hidden)` applies the output head; `forward` is `logits(hidden_states(x))` plus an optional loss.

```
token ids (B, T)
   |  tok_emb, then multiply by sqrt(640) = 25.3
   v
x (B, T, 640) ---> 18 x TransformerBlock -------------------------------------------+
                   layers 1-5 sliding, 6 global, 7-11 sliding, 12 global,           |
                   13-17 sliding, 18 global                                         |
                                                                                    v
                                                      final_norm (RMSNorm), out_head (Linear 640 -> 50,257)
                                                                                    |
                                                                                    v
                                                                         logits (B, T, 50257)
```

Inside each block the residual stream `x` passes through two sub-layers, each wrapped in a norm before and after (the "sandwich"):

```
x --+--> input_layernorm --> attention --> post_attention_layernorm --(+)--> x
    |                                                                  ^
    +------------------------------------------------------------------+
x --+--> pre_feedforward_layernorm --> GeGLU feed-forward --> post_feedforward_layernorm --(+)--> x
    |                                                                                         ^
    +-----------------------------------------------------------------------------------------+
```

The shape comes from [`config/model_config.json`](../config/model_config.json):

| Key | Value | Meaning |
|---|---|---|
| `vocab_size` | 50,257 | GPT-2 tokenizer (Gemma's own has 262,144 tokens) |
| `emb_dim` | 640 | width of the residual stream |
| `n_layers` | 18 | transformer blocks |
| `n_heads`, `head_dim` | 4, 256 | query heads and their size (4 x 256 = 1,024, wider than 640) |
| `n_kv_groups` | 1 | one key/value head shared by all 4 query heads |
| `hidden_dim` | 2,048 | feed-forward width |
| `sliding_window` | 512 | how far back a local layer can look |
| `rope_local_base`, `rope_base` | 10,000, 1,000,000 | RoPE bases for local and global layers |
| `context_length` | 32,768 | size of the precomputed RoPE tables |
| `query_pre_attn_scalar` | 256 | attention scores are scaled by 1/sqrt(256) |

The architecture diagram the README uses is [`architecture/architecture.png`](../architecture/architecture.png).

## Code tour

### Token embedding and the sqrt(emb_dim) scale

```python
x = self.tok_emb(input_ids) * (self.cfg["emb_dim"] ** 0.5)
```

`nn.Embedding` is a lookup table: row `i` is the 640-number vector for token `i`. Gemma multiplies it by sqrt(640) = 25.3, as the original transformer did. PyTorch initialises embedding rows from a standard normal, so after the scale each vector has an RMS of about 25. The first RMSNorm of every block rescales its input anyway, so the scale mainly decides how large the embedding is compared with what the blocks add to the residual stream. Official Gemma ties the embedding to the output layer; your implementation keeps them separate (see below) but keeps the scale.

### RMSNorm, computed in float32

[`block/rms_norm.py`](../block/rms_norm.py) (`RMSNorm`) divides each vector by its root mean square and multiplies by a learned per-channel gain:

y = x / sqrt(mean(x²) + eps) * (1 + w)

In words: rescale each position's vector to RMS 1, then let each channel grow or shrink. Unlike LayerNorm, it does not subtract the mean and has no bias. Two Gemma details:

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

The gain starts at zero and is applied as `1 + w`, so a fresh norm is exactly "rescale to RMS 1". The arithmetic runs in float32 even when autocast feeds it bfloat16, because a mean of squares over 640 channels loses precision in bfloat16; the result is cast back to the input dtype.

### RoPE with two bases

Attention by itself does not know token order. Rotary position embeddings (RoPE) encode position by rotating pairs of query and key channels by an angle proportional to the position. [`block/rope.py`](../block/rope.py) (`compute_rope_params`) builds cosine and sine tables once:

```python
inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))
positions = torch.arange(context_length, dtype=dtype)
angles = positions[:, None] * inv_freq[None, :]  # Shape: (context_length, head_dim // 2)
angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)
```

Pair `i` turns by `inv_freq[i]` radians per position. The first pair turns 1 radian per token (fine-grained, near positions), the last turns very slowly (coarse, far positions). `apply_rope` uses the rotate-half layout: channel `i` is paired with channel `i + head_dim/2`, not with its neighbour `i + 1`.

```python
x1 = x[..., : head_dim // 2]  # First half
x2 = x[..., head_dim // 2 :]  # Second half
rotated = torch.cat((-x2, x1), dim=-1)
x_rotated = (x * cos) + (rotated * sin)
```

For each pair this is the 2D rotation (x1, x2) -> (x1 cos - x2 sin, x2 cos + x1 sin). Because both query and key are rotated, their dot product depends only on the difference between their positions.

`Gemma3Model.__init__` builds two sets of tables: base 10,000 for sliding (local) layers and base 1,000,000 for global layers. A larger base makes every pair turn more slowly, so global layers can tell apart positions that are very far apart. The tables cover `context_length` = 32,768 positions; they are registered as non-persistent buffers, so they move with `.to(device)` but are not saved in checkpoints.

### Attention: multi-query, QK-norm and the query scalar

[`block/attention.py`](../block/attention.py) (`GroupedQueryAttention`) is grouped-query attention (GQA): `num_heads` query heads share `num_kv_groups` key/value heads. With `n_kv_groups = 1` every query head reads the same single key and value head, a special case called multi-query attention (MQA). The projections show it: queries map 640 to 4 x 256 = 1,024 numbers, keys and values map 640 to 1 x 256:

```python
self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
```

The forward pass, in order:

1. Project and reshape to `(B, heads, T, 256)`.
2. **QK-norm:** an RMSNorm over the 256 channels of every query and key vector. It keeps attention scores from growing without bound during training.
3. Apply RoPE to queries and keys.
4. `repeat_interleave` copies the single key/value head four times so the shapes line up with the queries.
5. Scale queries by `query_pre_attn_scalar ** -0.5` = 1/16. Here this equals the usual 1/sqrt(head_dim) because both are 256; Gemma keeps them as separate settings.
6. Scores `q @ k^T`, `masked_fill(mask, -inf)`, softmax, weighted sum of values, and `out_proj` back to 640.

The attention is written out by hand (no `scaled_dot_product_attention`), exactly as in your original code.

### Local and global masks

`Gemma3Model._create_masks` builds two boolean masks per forward pass, where `True` means "blocked":

- `mask_global = torch.triu(ones, diagonal=1)` blocks the future (column j > row i). This is the causal mask.
- `far_past = torch.triu(ones, diagonal=sliding_window).T` blocks keys that are `sliding_window` or more positions back.
- `mask_local = mask_global | far_past`: a sliding layer sees only the last `sliding_window` positions, itself included.

You will print both for a window of 4 under [Experiments](#experiments).

### The 5:1 layer pattern

`layer_types` in the config lists 18 entries: five `sliding_attention` layers, then one `full_attention`, three times over (layers 6, 12 and 18 are global). Sliding layers are cheap at long context because each query attends to at most 512 keys, and their KV cache can be capped at 512 positions. The global layers, every sixth, carry information across the whole sequence. Each block picks its mask and RoPE table in `TransformerBlock.forward`:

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

[`block/transformer.py`](../block/transformer.py) (`TransformerBlock`) has four RMSNorms. `input_layernorm` and `pre_feedforward_layernorm` normalise the input of each sub-layer (the usual pre-norm). Gemma adds `post_attention_layernorm` and `post_feedforward_layernorm` on each sub-layer's output before it is added back to the residual stream. Each contribution is rescaled to RMS 1 and then by a learned gain, so its size is set by that gain rather than by whatever the attention or feed-forward happened to output.

### GeGLU feed-forward

[`block/feedforward.py`](../block/feedforward.py) (`FeedForward`) is a gated feed-forward network:

```python
x = nn.functional.gelu(x_fc1, approximate="tanh") * x_fc2
return self.fc3(x)
```

`fc1` and `fc2` both expand 640 to 2,048. One branch goes through GELU and acts as a gate on the other, element by element; `fc3` projects back to 640. This "GELU-gated linear unit" (GeGLU) has three matrices instead of two, and it holds 43% of the model's parameters.

### Final norm and the untied output head

After the last block, `final_norm` rescales the stream and `out_head`, a `Linear(640, 50257, bias=False)`, turns each position into logits. In code these are the two steps `hidden_states` (ending with `return self.final_norm(x)`) and `logits` (`return self.out_head(hidden.to(self.cfg["dtype"]))`). With targets, `forward` also returns the mean cross-entropy over all positions. The split exists so later stages can reuse the trunk: the reward model (Chapter 6) and the PPO value head (Chapter 7) read `hidden_states` and put their own small head on top. `out_head` has its own weights, separate from `tok_emb`. Official Gemma ties them (one matrix for both); your implementation keeps them untied, which costs 32.2M extra parameters.

### generate()

`Gemma3Model.generate` is a plain sampling loop:

```python
ctx_len = self.cfg["context_length"]
finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
for _ in range(max_new_tokens):
    idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
    logits, _ = self(idx_cond)  # targets=None by default
    idx_next = sample_next(logits[:, -1, :], temperature, top_k).unsqueeze(1)
    idx = torch.cat((idx, idx_next), dim=1)
    if eos_id is not None:
        finished = finished | (idx_next.squeeze(1) == eos_id)
        if bool(finished.all()):
            break
return idx
```

`sample_next` lives in [`core/sampling.py`](../core/sampling.py) and is shared with the alignment code. With `temperature=0` it takes the argmax (greedy decoding); otherwise it divides the logits by the temperature, optionally keeps only the `top_k` best, and draws from the softmax. With `eos_id` set, the loop stops once every row has produced that id; rows that finish early keep sampling until the last one does. With the default arguments (`temperature=1.0`, no `eos_id`) it samples exactly as your original loop did.

One limit matters later: there is no KV cache, so each new token re-runs the full sequence. The alignment stages sample through `generate` in [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) instead, which batches prompts of different lengths by right-padding them, stops each row at end-of-text on its own, samples in float32, and returns only the new tokens.

## Run it

Run these from the repository root; each one is a script piped into `.venv/bin/python -`.

**Build the full model and count parameters.** `torch.device("meta")` creates tensors with shapes but no memory, so this is instant. Note the dtype override: `model_config.json` stores `"dtype": "bfloat16"` as a string, and the model needs a `torch.dtype`. `load_model_config(dtype=torch.float32)` from [`core/config.py`](../core/config.py) (re-exported by `architecture`) reads the file into a new dict and replaces that entry; every script builds the model with float32 weights (fix 1 in FIXES.md).

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model, load_model_config

cfg = load_model_config(dtype=torch.float32)
with torch.device("meta"):          # shapes only, no memory, no random init cost
    model = Gemma3Model(cfg)

groups = {"tok_emb": 0, "out_head": 0, "attention projections": 0, "feed-forward": 0, "RMSNorm scales": 0}
for name, p in model.named_parameters():
    if "norm" in name:            key = "RMSNorm scales"   # includes q_norm / k_norm
    elif name.startswith("tok_emb"):  key = "tok_emb"
    elif name.startswith("out_head"): key = "out_head"
    elif ".att." in name:         key = "attention projections"
    else:                         key = "feed-forward"
    groups[key] += p.numel()

total = sum(p.numel() for p in model.parameters())
for key, n in groups.items():
    print(f"{key:24s} {n:>12,d}  {100 * n / total:5.1f}%")
print(f"{'total':24s} {total:>12,d}")
EOF
```

```
tok_emb                    32,164,480   19.5%
out_head                   32,164,480   19.5%
attention projections      29,491,200   17.9%
feed-forward               70,778,880   43.0%
RMSNorm scales                 55,936    0.0%
total                     164,654,976
```

So the model you train has 164.7M parameters. The "270M" name comes from Google's model: its 262,144-token vocabulary needs 262,144 x 640 = 167,772,160 embedding parameters (shared with the output layer), plus the same 100,326,016 in the 18 blocks and final norm, about 268M in all. With GPT-2's 50,257 tokens the embedding shrinks to 32.2M, and untying adds a second copy for `out_head`.

Per block, the shapes are:

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model, load_model_config

with torch.device("meta"):
    model = Gemma3Model(load_model_config(dtype=torch.float32))
for name, p in model.blocks[0].named_parameters():
    print(f"{name:36s} {tuple(p.shape)}")
EOF
```

```
att.W_query.weight                   (1024, 640)
att.W_key.weight                     (256, 640)
att.W_value.weight                   (256, 640)
att.out_proj.weight                  (640, 1024)
att.q_norm.scale                     (256,)
att.k_norm.scale                     (256,)
ff.fc1.weight                        (2048, 640)
ff.fc2.weight                        (2048, 640)
ff.fc3.weight                        (640, 2048)
input_layernorm.scale                (640,)
post_attention_layernorm.scale       (640,)
pre_feedforward_layernorm.scale      (640,)
post_feedforward_layernorm.scale     (640,)
```

**Run a real forward pass on the Apple GPU** with random weights, float32 storage and bfloat16 autocast, as pre-training does:

```bash
.venv/bin/python - <<'EOF'
import math, torch
from architecture import Gemma3Model, load_model_config

torch.manual_seed(123)
model = Gemma3Model(load_model_config(dtype=torch.float32)).to("mps").eval()
x = torch.randint(0, 50257, (2, 512), device="mps")
y = torch.randint(0, 50257, (2, 512), device="mps")
with torch.no_grad(), torch.autocast(device_type="mps", dtype=torch.bfloat16):
    hidden = model.hidden_states(x)
    logits, loss = model(x, y)
print("weights dtype:", model.out_head.weight.dtype, "| hidden:", tuple(hidden.shape), "| logits:", tuple(logits.shape), logits.dtype)
print(f"loss at init: {loss.item():.2f}   (uniform guess would be ln(50257) = {math.log(50257):.2f})")
EOF
```

```
weights dtype: torch.float32 | hidden: (2, 512, 640) | logits: (2, 512, 50257) torch.bfloat16
loss at init: 10.99   (uniform guess would be ln(50257) = 10.82)
```

`hidden_states` returns 640 numbers per position; `logits` turns them into 50,257. An untrained model is close to a uniform guess over 50,257 tokens. Chapter 3's pre-training starts from about this number. Weights stay float32 while autocast produces bfloat16 logits.

## Experiments

These experiments use tiny configs, so they run in about a second on the CPU, plus the full config on the `meta` device where only shapes matter.

**1. Print the masks, and try generate().** A 2-layer model with a window of 4:

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model
from alignment.rl.sampling import generate as batched_generate

tiny = dict(vocab_size=100, context_length=64, emb_dim=32, n_heads=4, n_layers=2, hidden_dim=64,
            head_dim=8, qk_norm=True, n_kv_groups=1, rope_local_base=1e4, rope_base=1e6, sliding_window=4,
            layer_types=["sliding_attention", "full_attention"], dtype=torch.float32, query_pre_attn_scalar=8)
torch.manual_seed(0)
model = Gemma3Model(tiny).eval()

mask_global, mask_local = model._create_masks(8, "cpu")
print("mask_global (1 = blocked)\n", mask_global.int())
print("mask_local  (1 = blocked)\n", mask_local.int())
print("tokens each row may see, local:", (~mask_local).sum(dim=1).tolist())

prompt = torch.tensor([[1, 2, 3]])
print("generate, T=1.0:          ", model.generate(prompt, max_new_tokens=5).tolist())
print("generate, T=0 (greedy):   ", model.generate(prompt, max_new_tokens=5, temperature=0).tolist())
greedy = model.generate(prompt, max_new_tokens=5, temperature=0)[0, 3:].tolist()
print("generate, T=0, eos_id=%d: " % greedy[1], model.generate(prompt, max_new_tokens=5, temperature=0, eos_id=greedy[1]).tolist())
print("alignment batched, T=0:   ", batched_generate(model, [[1, 2, 3]], max_new_tokens=5, temperature=0))
EOF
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

The masks match the ASCII drawings in `_create_masks`: from row 4 on, a local row sees exactly 4 positions. The last four lines are experiment 6.

**2. Check causality and the sliding window by behaviour, not by reading the mask.** Change one input token, run the model twice, and list the output positions whose logits moved:

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model

def tiny(layer_types):
    return {
        "vocab_size": 100, "context_length": 64, "emb_dim": 32, "n_heads": 4,
        "n_layers": len(layer_types), "hidden_dim": 64, "head_dim": 8, "qk_norm": True,
        "n_kv_groups": 1, "rope_local_base": 10000.0, "rope_base": 1000000.0,
        "sliding_window": 4, "layer_types": layer_types,
        "dtype": torch.float32, "query_pre_attn_scalar": 8,
    }

def positions_changed(model, flip_at, seq_len=16):
    """Change one input token and list the output positions whose logits move."""
    torch.manual_seed(1)
    ids = torch.randint(0, 100, (1, seq_len))
    edited = ids.clone()
    edited[0, flip_at] = (edited[0, flip_at] + 1) % 100
    with torch.no_grad():
        a, _ = model(ids)
        b, _ = model(edited)
    moved = (a - b).abs().amax(dim=-1)[0] > 1e-6
    return moved.nonzero().flatten().tolist()

for layers in (["sliding_attention"], ["sliding_attention"] * 2, ["full_attention"]):
    torch.manual_seed(0)
    model = Gemma3Model(tiny(layers)).eval()
    print(f"{str(layers):50s} change token 0 -> moves {positions_changed(model, 0)}")

torch.manual_seed(0)
model = Gemma3Model(tiny(["sliding_attention", "full_attention"])).eval()
print("causality: change token 10 -> moves", positions_changed(model, 10))
EOF
```

```
['sliding_attention']                              change token 0 -> moves [0, 1, 2, 3]
['sliding_attention', 'sliding_attention']         change token 0 -> moves [0, 1, 2, 3, 4, 5, 6]
['full_attention']                                 change token 0 -> moves [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
causality: change token 10 -> moves [10, 11, 12, 13, 14, 15]
```

One sliding layer lets token 0 reach 4 positions. Two stacked sliding layers reach 7, because position 6 sees position 3, which already saw position 0. A global layer reaches everything after it. And no position before 10 moves when token 10 changes: the model is causal.

**3. Does the sliding window matter during pre-training?** Compare the two masks of the full config at three lengths:

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model, load_model_config

with torch.device("meta"):
    model = Gemma3Model(load_model_config(dtype=torch.float32))
for seq_len in (128, 512, 640):
    g, l = model._create_masks(seq_len, "cpu")
    print(f"seq_len {seq_len}: local mask == global mask? {torch.equal(g, l)}; "
          f"extra blocked pairs in local: {int((l & ~g).sum())}")
print("RoPE table shape:", tuple(model.cos_local.shape), "x 4 tables")
EOF
```

```
seq_len 128: local mask == global mask? True; extra blocked pairs in local: 0
seq_len 512: local mask == global mask? True; extra blocked pairs in local: 0
seq_len 640: local mask == global mask? False; extra blocked pairs in local: 8256
RoPE table shape: (32768, 256) x 4 tables
```

At `block_size` 512 the window of 512 never blocks anything: the farthest key is 511 positions back. During pre-training, sliding and global layers differ only in their RoPE base. The window starts to bite in SFT and RLHF, where sequences reach about 640 tokens.

**4. RMSNorm and RoPE in isolation.** A fresh `RMSNorm(640)` on a bfloat16 input of RMS about 25, then a fixed query and key placed at different positions and rotated with RoPE (base 10,000, head_dim 256):

```bash
.venv/bin/python - <<'EOF'
import torch
from block.rms_norm import RMSNorm
from block.rope import compute_rope_params, apply_rope

torch.manual_seed(0)
x = 25 * torch.randn(1, 3, 640, dtype=torch.bfloat16)
y = RMSNorm(640)(x)
rms = lambda t: [round(v, 4) for v in t.float().pow(2).mean(-1).sqrt()[0].tolist()]
print("dtype in/out:", x.dtype, y.dtype, "| RMS before:", rms(x), "| after:", rms(y))

cos, sin = compute_rope_params(head_dim=256, theta_base=10_000, context_length=64)
q, k = torch.randn(256), torch.randn(256)
def rotated(vec, pos):                      # place vec at position pos, apply RoPE, read it back
    seq = torch.zeros(1, 1, 64, 256)
    seq[0, 0, pos] = vec
    return apply_rope(seq, cos, sin)[0, 0, pos]
for pq, pk in ((5, 3), (45, 43), (45, 3)):
    print(f"q at {pq:2d}, k at {pk:2d}: score {(rotated(q, pq) @ rotated(k, pk)).item():.4f}")
for base in (10_000, 1_000_000):
    c, s = compute_rope_params(head_dim=256, theta_base=base, context_length=2)
    print(f"base {base:>9,}: slowest pair turns {torch.atan2(s[1, 127], c[1, 127]).item():.2e} rad/position")
EOF
```

```
dtype in/out: torch.bfloat16 torch.bfloat16 | RMS before: [25.7568, 25.6657, 25.568] | after: [1.0002, 1.0002, 1.0002]
q at  5, k at  3: score -5.3333
q at 45, k at 43: score -5.3333
q at 45, k at  3: score 1.7627
base    10,000: slowest pair turns 1.07e-04 rad/position
base 1,000,000: slowest pair turns 1.11e-06 rad/position
```

The norm brings every vector to RMS 1 and hands back bfloat16. The same query and key two positions apart get the same score at positions 5/3 and 45/43: RoPE encodes relative position. Pair 0 turns 1 radian per position at either base; the slowest pair completes a turn every 2π / 1.07e-4 ≈ 58,700 positions with base 10,000, and every ≈ 5.7 million positions with base 1,000,000.

**5. Why multi-query attention: KV-cache memory.** A KV cache stores each layer's keys and values for past tokens so that generation does not recompute them. The baseline has none, but the arithmetic shows what MQA buys any implementation that adds one. Per token: 2 tensors x KV heads x 256 channels x 18 layers x 2 bytes (bfloat16):

```bash
.venv/bin/python - <<'EOF'
# KV cache size per sequence: 2 tensors (K and V) x kv heads x head_dim x layers x tokens x bytes
layers, head_dim, bytes_bf16 = 18, 256, 2
for name, kv_heads in (("MQA (n_kv_groups=1)", 1), ("MHA (4 kv heads)", 4)):
    per_token = 2 * kv_heads * head_dim * layers * bytes_bf16
    for tokens in (512, 32_768):
        print(f"{name:20s} {tokens:>6,d} tokens: {per_token * tokens / 2**20:8.1f} MiB  ({per_token:,d} bytes/token)")
EOF
```

```
MQA (n_kv_groups=1)     512 tokens:      9.0 MiB  (18,432 bytes/token)
MQA (n_kv_groups=1)  32,768 tokens:    576.0 MiB  (18,432 bytes/token)
MHA (4 kv heads)        512 tokens:     36.0 MiB  (73,728 bytes/token)
MHA (4 kv heads)     32,768 tokens:   2304.0 MiB  (73,728 bytes/token)
```

Sharing one key/value head cuts the cache by 4x, per sequence. It also saves weights. Build the full config with `"n_kv_groups": 4` (one key/value head per query head, which is ordinary multi-head attention) and compare:

```bash
.venv/bin/python - <<'EOF'
import torch
from architecture import Gemma3Model, load_model_config

for groups in (1, 4):
    with torch.device("meta"):
        m = Gemma3Model({**load_model_config(dtype=torch.float32), "n_kv_groups": groups})
    att = sum(p.numel() for n, p in m.named_parameters() if ".att.W_" in n or ".att.out_proj" in n)
    total = sum(p.numel() for p in m.parameters())
    print(f"n_kv_groups={groups}: attention projections {att:,d}, total {total:,d}")
EOF
```

```
n_kv_groups=1: attention projections 29,491,200, total 164,654,976
n_kv_groups=4: attention projections 47,185,920, total 182,349,696
```

**6. generate(): sampling, greedy and early stop.** Look at the last four lines of experiment 1. `temperature=1.0` samples. `temperature=0` is greedy, so it always gives the same tokens (61, 94, ...). With `eos_id` set to the second greedy token (94, standing in for `<|endoftext|>` in this 100-token toy vocabulary), generation stops right after producing it. The alignment sampler, given the same greedy setting, returns the same five new tokens without the prompt; its own `eos_id` is 50256, which this vocabulary cannot produce.

## Exercises

1. How many parameters would the model have if `out_head` shared its weight with `tok_emb` (tied embeddings)?
2. A stack of five sliding layers with window 512 sits before the first global layer. How far back can information reach by the end of layer 5? Use experiment 2 to find the rule.
3. The attention scale is `query_pre_attn_scalar ** -0.5`. What is it in this config, and what would it be if you changed `head_dim` to 128 but left `query_pre_attn_scalar` at 256?
4. `Gemma3Model(load_model_config())`, with the config exactly as stored in the JSON file, fails. Why, and what does every script do about it?

<details><summary>Answer</summary>

1. 164,654,976 - 32,164,480 = 132,490,496.
2. One sliding layer reaches w positions (itself and w - 1 back); each extra layer adds w - 1 more. Experiment 2 shows 4 and then 7 for w = 4, so L layers reach L(w - 1) + 1 positions: 5 x 511 + 1 = 2,556.
3. 256 ** -0.5 = 1/16 = 0.0625 in both cases. `GroupedQueryAttention.__init__` uses `head_dim ** -0.5` only when `query_pre_attn_scalar` is `None`; with `head_dim` 128 that fallback would have been about 0.088.
4. The JSON stores `"dtype": "bfloat16"`, a string, and `nn.Embedding` needs a `torch.dtype`: `TypeError: empty(): argument 'dtype' must be torch.dtype, not str`. `PreTrainer.from_config` in [`training/pre_trainer.py`](../training/pre_trainer.py) builds the model with `{**model_config, "dtype": runtime.param_dtype}` (float32), and the alignment code's `build_lm` in [`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) also uses float32. In your own snippets, call `load_model_config(dtype=torch.float32)`.

</details>

## On this Mac / on the DGX

Everything in this chapter runs on the Mac in seconds; only the full-size forward pass uses the GPU (`mps`). Two architecture facts set the cost of the later stages on either machine:

- **No KV cache.** Generating 256 tokens runs 256 full forward passes over a growing sequence. On the M4 Max this is why a PPO step with batch 8 and 256 new tokens takes about 30 s, 94% of it sampling (Chapter 7). On the DGX the same code takes the CUDA path with bfloat16 autocast; it will be faster, and the profile of your own run tells you whether sampling still dominates.
- **Manual attention.** Scores are a full `(B, 4, T, T)` tensor per layer. At T = 512 that is 1 million scores per layer per sequence; at 32,768 (the RoPE table length) it would be 4 x 32,768² ≈ 4.3 billion, about 8.6 GB in bfloat16 for one layer of one sequence. Pre-training uses 512, and the alignment stages stay under about 640.

## Recap

- Token ids are embedded, scaled by sqrt(640), passed through 18 blocks and normalised (`hidden_states`), then projected to 50,257 logits by an untied `out_head` (`logits`); later stages reuse `hidden_states` for their own heads.
- RMSNorm rescales each vector to RMS 1, runs in float32 and uses a `(1 + w)` gain that starts at zero.
- RoPE rotates query/key channel pairs in the rotate-half layout; local layers use base 10,000 and global layers 1,000,000.
- Attention has 4 query heads and 1 shared key/value head (MQA), QK-norm, and a 1/16 score scale.
- Five sliding-window layers (512) alternate with one global layer, three times; at `block_size` 512 the window blocks nothing.
- Each block has sandwich norms and a GeGLU feed-forward that holds 43% of the 164.7M parameters.
- `generate()` samples with `core/sampling.py: sample_next` (temperature 0 = greedy) and can stop at an `eos_id`, but has no KV cache; the alignment stages use the batched sampler in `alignment/rl/sampling.py`.

Next: [Chapter 2 — Preparing TinyStories](02-data.md).
