# Chapter 1 — Foundations: attention from first principles

> You will build every piece of a transformer block by hand, in plain PyTorch and NumPy, check each one against PyTorch's own implementation, and assemble one block at the width of your size preset.

**Time:** ~60 min reading, ~5 min running.  **Needs:** Chapter 0 (a working `.venv`). No earlier outputs; nothing here uses the repository's model code.

## Why this matters

Chapter 2 reads Gemma 3's model code, and every later chapter trains or samples it. That code is compact and makes several choices at once (grouped-query attention, RoPE, RMSNorm with a `1 + w` gain, a gated feed-forward, two norms around every sub-layer). If you meet all of them together, it is hard to tell which line does the essential work and which is a refinement. This chapter builds the essential version first, from nothing but matrix products, with numbers small enough to check on paper. Chapter 2 then feeds Gemma's own weights to these hand-built functions and shows that the outputs agree to float32 rounding, so you know exactly what each extra line in the real model adds.

## The idea

A decoder-only language model turns a sequence of token ids into, at every position, a score for every possible next token. It does that in four steps:

1. **Embed.** Look up a vector for every token id and give it a sense of position.
2. **Mix across positions (attention).** Each position builds a weighted average of information from itself and earlier positions.
3. **Transform each position (feed-forward).** A small two-layer network processes every position on its own.
4. **Repeat and read out.** Steps 2 and 3 form one block; a model stacks many blocks, then a final linear layer turns each vector into vocabulary scores (logits).

Each block adds its results to a running vector per position, the **residual stream**, and normalises its inputs first so the numbers stay in a stable range.

**Figure:** One pre-norm transformer block, as this chapter builds it in `one_block.py`

```mermaid
flowchart TD
    x0(["residual stream x (B, T, d)"]) --> n1["norm"] --> att["causal multi-head attention"] --> add1(("+"))
    x0 -->|"residual"| add1
    add1 --> n2["norm"] --> ff["feed-forward (gated GELU)"] --> add2(("+"))
    add1 -->|"residual"| add2
    add2 --> x2(["residual stream x (B, T, d)"])
```

### Embeddings and positions

A token **embedding** is a table with one learned row per token id; looking up row `i` is the same as multiplying a one-hot vector by the table. Attention by itself is blind to order: if you shuffle the inputs, every output is shuffled the same way and nothing else changes. So the model needs to know where each token sits. The two classic answers:

- **Learned positions:** a second table with one row per position, added to the token vectors and trained like any weight. Simple, but the model knows nothing about positions beyond the table's length.
- **Sinusoidal positions** (the original transformer, Vaswani et al. 2017): fixed numbers, no parameters. Pair `i` of dimensions holds `sin(p / 10000^(2i/d))` and `cos(p / 10000^(2i/d))` for position `p`. The first pair turns fast (one radian per position), the last pair very slowly. Moving `k` positions rotates every (sin, cos) pair by a fixed angle, so a relative offset is a linear function of the encoding.

Gemma 3 uses neither: it uses **RoPE**, which applies that same rotation directly to the queries and keys inside attention. Chapter 2 shows it; the rotation check in the first script below is the idea it is built on.

### Attention, step by step

Each position has a vector `x`. Attention gives every position three roles, each a linear projection of `x`:

- a **query** `q = x W_q`: what this position is looking for;
- a **key** `k = x W_k`: what this position offers to others;
- a **value** `v = x W_v`: what this position hands over when it is chosen.

The score of query `i` against key `j` is their dot product. The scores are divided by `sqrt(d)` (the width of `q` and `k`), turned into weights with a softmax over the keys, and the output of position `i` is the weighted sum of the values. In one line, for all positions at once:

`Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + M) V`

`M` is the **causal mask**: 0 where query `i` may see key `j` (that is, `j <= i`) and minus infinity where it may not. A language model predicts the next token, so position `i` must not read positions after it; `exp(-inf) = 0` gives those keys zero weight.

**Why divide by sqrt(d)?** If the entries of `q` and `k` have mean 0 and variance 1, their dot product is a sum of `d` such products and has variance `d`. Without the scale, scores spread out more as models get wider, the softmax puts almost all weight on one key, and the gradient for every other key nearly vanishes. Dividing by `sqrt(d)` brings the spread back to about 1 at every width.

### From one head to many

One attention head can only compute one kind of weighting at a time. **Multi-head attention** splits the width `d` into `h` heads of `d / h` channels, runs attention in each head separately (each head learns its own notion of "relevant"), concatenates the head outputs back to width `d`, and mixes them with one more projection `W_o`. The cost is the same as one wide head, because the projections are the same size.

**Grouped-query attention (GQA)** lets several query heads share one key/value head. With `h` query heads and `g` key/value heads, each key/value head serves `h / g` query heads. **Multi-query attention (MQA)** is the extreme `g = 1`, which Gemma 3 270M uses. Fewer key/value heads mean fewer weights and, more importantly, fewer numbers to store per token when generating (the KV cache of Chapter 6). Quality usually drops only a little.

**Table:** Multi-head, grouped-query and multi-query attention for h query heads of width d_head

| Variant | Key/value heads | K and V numbers stored per token and layer | Used by |
|---|---|---|---|
| Multi-head (MHA) | `h` | `2 x h x d_head` | the original transformer |
| Grouped-query (GQA) | `g`, with `1 < g < h` | `2 x g x d_head` | many recent large models |
| Multi-query (MQA) | 1 | `2 x d_head` | Gemma 3 270M and every preset here |

### The feed-forward network

After attention has mixed information across positions, a two-layer network transforms each position separately: widen (`d` to about 4`d`), apply a non-linearity, narrow back to `d`. The non-linearity in most modern models is **GELU**, `x * Phi(x)` with `Phi` the standard normal distribution function: a smooth version of ReLU that lets small negative values through a little. A **gated** feed-forward (GLU family; with GELU it is called GeGLU) uses two widening matrices: one goes through GELU and acts as a gate that scales the other, element by element, before the narrowing matrix. It has three matrices instead of two, so gated models use a smaller hidden width for the same parameter budget.

### LayerNorm and RMSNorm

A **norm** rescales each position's vector so its size is stable no matter what the layer before it produced. **LayerNorm** subtracts the mean of the vector's entries and divides by their standard deviation, then applies a learned per-channel gain and bias. **RMSNorm** skips the mean: it divides by the root mean square `sqrt(mean(x^2))` and applies only a gain. It is cheaper, has half the parameters, and works as well in practice, so Gemma 3 uses it.

### The residual stream

Each sub-layer's output is **added** to its input instead of replacing it: `x = x + attention(norm(x))`, then `x = x + ffn(norm(x))`. The vector of each position is a stream that every layer reads from and writes to. Because the identity path is always there, the gradient reaches early layers directly, and a block that has nothing useful to add can learn to add almost nothing. Putting the norm on the sub-layer's input ("pre-norm") keeps the stream itself un-normalised, which is the layout of modern models.

## Code tour

All the hand-built pieces live in one file, [`tutorial/code/foundations/handmade.py`](code/foundations/handmade.py). Weights multiply from the right (`y = x @ W` with `W` of shape `(d_in, d_out)`), and a mask is boolean with `True` meaning "blocked", the same convention as the repository's model. The core is twelve lines:

```python
def attention(q, k, v, mask=None, scale=None):
    scale = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = softmax(scores)
    return weights @ v, weights

def causal_mask(seq_len, window=None, device=None):
    i = torch.arange(seq_len, device=device)[:, None]
    j = torch.arange(seq_len, device=device)[None, :]
    blocked = j > i
    return blocked if window is None else blocked | (i - j >= window)
```

`softmax` subtracts each row's maximum before `exp`, so large scores cannot overflow; a row that is `-inf` except on the diagonal still has one finite entry. `causal_mask` also takes a `window`, which Chapter 2 needs for Gemma's sliding-window layers: it blocks keys `window` or more positions back.

Multi-head attention splits the projected width into heads, shares key/value heads between groups of query heads with `repeat_interleave`, and concatenates the result:

```python
q = split_heads(x @ w_q, n_heads)                  # (B, n_heads, T, d_head)
k = split_heads(x @ w_k, n_kv_heads)               # (B, n_kv_heads, T, d_head)
v = split_heads(x @ w_v, n_kv_heads)
if qk_transform is not None:
    q, k = qk_transform(q, k)
group = n_heads // n_kv_heads                      # query heads that share one key/value head
k = k.repeat_interleave(group, dim=1)
v = v.repeat_interleave(group, dim=1)
out, weights = attention(q, k, v, mask, scale)
return merge_heads(out) @ w_o, weights
```

`qk_transform` is a hook for Chapter 2: it is where Gemma's extra steps on queries and keys (QK-norm and RoPE) go. The norms and the feed-forward are one line each:

```python
return (x - mean) / torch.sqrt(var + eps) * gain + bias                         # layer_norm
return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gain         # rms_norm
return (gelu(x @ w_gate, approximate) * (x @ w_up)) @ w_down                    # gated_feed_forward
```

The scripts next to it each demonstrate one idea and print real numbers: `positions.py`, `attention_by_hand.py`, `scaling.py`, `multi_head.py`, `feed_forward.py`, `norms.py` and `one_block.py`.

## Run it

Run every command from the repository root. The setup block sets the size preset and the device (this chapter only uses the preset's widths in the last script, and writes one figure to `runs/tutorial/$SIZE/foundations/`):

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** Nothing: this chapter needs no earlier outputs, only the environment of Chapter 0. The outputs below were produced on the CPU (`DEVICE=cpu`); on a GPU the numbers agree except possibly the last digit of the "max diff" lines, which measure float32 rounding.

**1. Embeddings and positions.**

```bash
.venv/bin/python tutorial/code/foundations/positions.py --size "$SIZE" --device "$DEVICE"
```

```
token ids of 'the cat sat': [0, 1, 2]
embedding rows (lookup):
 [[-1.126 -1.152 -0.251 -0.434]
 [ 0.849  0.692 -0.316 -2.115]
 [ 0.468 -0.158  1.444  0.266]]
one-hot @ table equals the lookup: True
token + learned position, shape (3, 4)
 [[-1.342 -1.895  0.312 -0.174]
 [ 0.675  0.013  0.622 -1.626]
 [ 1.671 -0.073  0.244  0.261]]

sinusoidal, dim 8, positions 0-4 (columns: sin, cos of pair 0, sin, cos of pair 1, ...):
[[ 0.     1.     0.     1.     0.     1.     0.     1.   ]
 [ 0.841  0.54   0.1    0.995  0.01   1.     0.001  1.   ]
 [ 0.909 -0.416  0.199  0.98   0.02   1.     0.002  1.   ]
 [ 0.141 -0.99   0.296  0.955  0.03   1.     0.003  1.   ]
 [-0.757 -0.654  0.389  0.921  0.04   0.999  0.004  1.   ]]
dot product of position 20 with position 20 + d (dim 64): d=0: 32.00, d=1: 30.92, d=2: 28.30, d=4: 23.93, d=8: 22.41, d=16: 19.37, d=32: 19.55
PE[p+3] is a rotation of PE[p]: max error 2.9e-06
wrote runs/tutorial/small/foundations/sinusoidal_positions.png
```

The lookup is the one-hot product, as promised. The learned position table here is random (an untrained model's), so adding it simply moves each token vector. In the sinusoidal table the first pair (columns 0 and 1) changes a lot from one position to the next and the last pair (columns 6 and 7) barely moves: fast and slow clocks. Every position's encoding has the same length (dot product with itself = 32 = 64 dimensions / 2), and the similarity to a nearby position falls as the distance grows, so the model can tell near from far. The last line confirms that the encoding of position `p + 3` is exactly a rotation of the encoding of `p`. Open `runs/tutorial/$SIZE/foundations/sinusoidal_positions.png` to see the whole 64 x 64 table: narrow stripes on the left (fast pairs), broad bands on the right (slow pairs).

**2. Attention by hand.** Four tokens, "the cat sat on", each a vector of 4 numbers, and three 4 x 2 weight matrices of zeros and ones, so every step can be checked with pencil and paper:

```bash
.venv/bin/python tutorial/code/foundations/attention_by_hand.py --size "$SIZE" --device "$DEVICE"
```

```
Q = X W_q:
   the    2.000    0.000
   cat    0.000    3.000
   sat    1.000    1.000
    on    1.000    1.000
K = X W_k:
   the    1.000    1.000
   cat    2.000    1.000
   sat    2.000    0.000
    on    0.000    2.000
V = X W_v:
   the    2.000    1.000
   cat    0.000    1.000
   sat    1.000    1.000
    on    1.000    0.000
scores = Q K^T (row = query, column = key):
   the    2.000    4.000    4.000    0.000
   cat    3.000    3.000    0.000    6.000
   sat    2.000    3.000    2.000    2.000
    on    2.000    3.000    2.000    2.000
scaled = scores / sqrt(2):
   the    1.414    2.828    2.828    0.000
   cat    2.121    2.121    0.000    4.243
   sat    1.414    2.121    1.414    1.414
    on    1.414    2.121    1.414    1.414
softmax without a mask (rows sum to 1):
   the    0.106    0.434    0.434    0.026
   cat    0.096    0.096    0.011    0.797
   sat    0.199    0.403    0.199    0.199
    on    0.199    0.403    0.199    0.199
causal weights = softmax(scaled + mask):
   the    1.000    0.000    0.000    0.000
   cat    0.500    0.500    0.000    0.000
   sat    0.248    0.503    0.248    0.000
    on    0.199    0.403    0.199    0.199
  row 'sat' by hand: exp(1.414), exp(2.121), exp(1.414) = 4.113, 8.342, 4.113; divided by their sum 16.569
output = weights @ V:
   the    2.000    1.000
   cat    1.000    1.000
   sat    0.745    1.000
    on    0.796    0.801

handmade.attention vs NumPy: max diff 4.7e-08
torch scaled_dot_product_attention vs NumPy: max diff 1.1e-07
change 'on' -> how much each output row moves: the 0.000, cat 0.000, sat 0.000, on 8.801
```

Follow one row. The query of "cat" is (0, 3). Its dot product with the key of "the", (1, 1), is 3; with "cat", (2, 1), also 3; with "on", (0, 2), it would be 6, the best match of the row. Without a mask, "cat" would put 0.797 of its attention on "on", a word that comes after it: the model would be reading the answer. The causal mask sets those future scores to minus infinity, so "cat" splits its attention between "the" and itself, 0.5 each, and its output is the average of their values: 0.5 x (2, 1) + 0.5 x (0, 1) = (1, 1). The "sat" line shows the softmax done by hand: three exponentials divided by their sum, 8.342 / 16.569 = 0.503. "the" can only see itself, so its output is its own value. "sat" and "on" have the same query, but different outputs, because they may see different keys.

The two PyTorch implementations agree with NumPy to float32 rounding, PyTorch's fused `scaled_dot_product_attention` included. The last line is the causality test: changing the last token's vector moves only its own output.

**3. Why the scores are divided by sqrt(d).** Random unit-variance queries and keys at five widths, with 16 keys per query:

```bash
.venv/bin/python tutorial/code/foundations/scaling.py --size "$SIZE" --device "$DEVICE"
```

```
2000 random queries, 16 random keys each; uniform attention would give max weight 0.062
    d   std(q.k)   sqrt(d)   max weight, raw   max weight, / sqrt(d)
    4       2.01      2.00             0.424                   0.235
   16       4.03      4.00             0.687                   0.244
   64       7.99      8.00             0.843                   0.246
  256      16.04     16.00             0.923                   0.247
 1024      31.98     32.00             0.959                   0.245
```

The spread of the raw scores is `sqrt(d)`, as the variance argument predicts. Without scaling, a query at width 256 puts 92% of its attention on one key before any training has happened; with scaling, the largest weight stays near 0.25 at every width, so the softmax starts out soft and every key gets a gradient.

**4. Multi-head and grouped-query attention.** Width 8, four positions, two heads; then four query heads sharing 4, 2 or 1 key/value heads:

```bash
.venv/bin/python tutorial/code/foundations/multi_head.py --size "$SIZE" --device "$DEVICE"
```

```
x (1, 4, 8) -> Q, K, V (1, 4, 8)
split into 2 heads: (1, 2, 4, 4)   (batch, head, position, d_head)
per-head weights (1, 2, 4, 4); output per head (1, 2, 4, 4)
  head 0, last query's weights: [0.23, 0.207, 0.348, 0.216]
  head 1, last query's weights: [0.061, 0.121, 0.742, 0.076]
concatenate heads -> (1, 4, 8); project with W_o (8, 8) -> (1, 4, 8)
torch.nn.MultiheadAttention vs by hand: max diff 1.2e-07

4 query heads of 2; key/value heads shared in groups:
  MHA n_kv_heads=4: projection weights 256, K+V numbers cached per token 16, equals MHA with copied K/V weights: True
  GQA n_kv_heads=2: projection weights 192, K+V numbers cached per token  8, equals MHA with copied K/V weights: True
  MQA n_kv_heads=1: projection weights 160, K+V numbers cached per token  4, equals MHA with copied K/V weights: True
```

The shapes show the whole recipe: split `(1, 4, 8)` into two heads of 4, attend per head, concatenate back to 8, project. The two heads look at the same positions in different ways (head 1 is far more peaked on position 2). Loading the same weights into `torch.nn.MultiheadAttention` gives the same output. The second part shows what sharing means: grouped-query attention is exactly multi-head attention whose key and value weights are copied between the heads of a group, so it can only express a subset of what multi-head attention can, with fewer weights (192 and 160 instead of 256) and a smaller cache (8 and 4 numbers per token instead of 16).

**5. The feed-forward network.**

```bash
.venv/bin/python tutorial/code/foundations/feed_forward.py --size "$SIZE" --device "$DEVICE"
```

```
x               -3.00   -1.00   -0.50    0.00    0.50    1.00    3.00
relu           0.0000  0.0000  0.0000  0.0000  0.5000  1.0000  3.0000
gelu (erf)    -0.0040 -0.1587 -0.1543  0.0000  0.3457  0.8413  2.9960
gelu (tanh)   -0.0036 -0.1588 -0.1543  0.0000  0.3457  0.8412  2.9964
vs torch.nn.functional.gelu: erf max diff 1.8e-07, tanh max diff 1.8e-07

classic MLP: (1, 4, 8) -> widen to (1, 4, 32) -> GELU -> (1, 4, 8), parameters 512
gated MLP:   (1, 4, 8) -> gate and up (1, 4, 24) each -> gelu(gate) * up -> (1, 4, 8), parameters 576
position 2 run alone equals position 2 in the batch: True
```

GELU equals ReLU for large inputs of either sign, but is smooth around zero and slightly negative just below it. The tanh approximation, which Gemma uses, differs from the exact form by less than 0.001. The gated MLP at hidden width 3 x 8 has 3 x 8 x 24 = 576 weights, close to the classic MLP's 2 x 8 x 32 = 512. The last line is the defining property of the feed-forward: a position's output depends on that position alone.

**6. LayerNorm and RMSNorm.**

```bash
.venv/bin/python tutorial/code/foundations/norms.py --size "$SIZE" --device "$DEVICE"
```

```
x = [1.0, 2.0, 3.0, 10.0]: mean 4.000, std 3.536, rms 5.339
LayerNorm(x) = [-0.849, -0.566, -0.283, 1.697]   mean 0.000, std 1.000
RMSNorm(x)   = [0.187, 0.375, 0.562, 1.873]   mean 0.749, rms 1.000
vs torch.nn.LayerNorm: max diff 0.0e+00; vs torch.nn.RMSNorm: max diff 6.0e-08
x * 7: LayerNorm unchanged True, RMSNorm unchanged True
x + 5: LayerNorm unchanged True, RMSNorm unchanged False
learned parameters for width 4: LayerNorm 8 (gain and bias), RMSNorm 4 (gain only)
```

Check RMSNorm by hand: the mean of 1, 4, 9 and 100 is 28.5, its square root 5.339, and 10 / 5.339 = 1.873. Both norms ignore a rescaling of the whole vector; only LayerNorm also ignores a constant added to every entry, because it subtracts the mean. RMSNorm keeps that information and saves the bias.

**7. One block at your preset's width.** The pieces assembled into the pre-norm block of the figure above, with RMSNorm, causal multi-query attention and the gated MLP, at the widths of `config/sizes/$SIZE/model_config.json`:

```bash
.venv/bin/python tutorial/code/foundations/one_block.py --size "$SIZE" --device "$DEVICE"
```

With `SIZE=small`:

```
preset small: emb_dim 256, 4 query heads x 64, 1 key/value head(s), hidden 768
  attn  (2, 8, 256)
  mid   (2, 8, 256)
  mlp   (2, 8, 256)
  out   (2, 8, 256)
block parameters: 754,176
residual stream rms: input 1.000, + attention 0.715, + mlp 0.667 -> output 1.388
change the last position -> rows that move: [7]
 1 blocks: gradient rms at the input, with residuals 2.032e+00, without 1.908e+00
 4 blocks: gradient rms at the input, with residuals 4.471e+00, without 5.283e+00
16 blocks: gradient rms at the input, with residuals 1.181e+01, without 5.495e+02
```

Every intermediate tensor keeps the shape `(batch, positions, emb_dim)`: a block maps the residual stream to a residual stream of the same shape, which is what lets models stack them. The 754,176 parameters are the attention projections (256 x 256 for queries and the output, 256 x 64 for the single key and value head: 163,840), the gated MLP (3 x 256 x 768 = 589,824) and two norm gains (512). Both sub-layers add something of about the same size as the input to the stream. Changing the last position changes only the last row of the output: the whole block is causal, because attention is and the MLP is position-wise.

The last three lines stack random blocks and measure the gradient that reaches the input. With residual connections it grows gently with depth (2.0 to 11.8 from 1 to 16 blocks), because every block's identity path carries the gradient straight through. Without them, the gradient must pass through every sub-layer in turn and its size swings by a factor of almost 300 over the same depths; in an untrained deep network such swings, up or down, are what make training unstable.

## Experiments

1. **Remove the scale.** In `attention_by_hand.py`, change `scaled = scores / np.sqrt(q.shape[1])` to `scaled = scores` and rerun. Row "cat" of the unmasked softmax becomes even more peaked on "on". Put the line back afterwards.
2. **Turn the mask off.** In `check_with_torch` of the same script, pass `None` instead of `causal_mask(4, device=device)` to the second `attention` call. Now every row moves when "on" changes: without the mask, earlier positions read later ones.
3. **Other widths.** Run `one_block.py --size tiny --device "$DEVICE"` and `--size full`, and compare the parameter counts with the `small` run above (Exercise 5 derives the `tiny` number). The shapes change, the structure does not.
4. **Sinusoidal at another base.** In `show_sinusoidal` of `positions.py`, build the table with `sinusoidal_table(64, 64, base=100.0)`. Every pair now turns faster, so the similarity to distant positions falls much further: at distance 32 it drops to about 3.9 instead of 19.6. A smaller base distinguishes nearby positions better and far ones worse; Gemma's two RoPE bases (Chapter 2) make exactly this trade per layer.

## Exercises

1. Using the printed scaled scores, compute by hand the causal weights of the row "on" and its output. Do you get (0.796, 0.801)?
2. Why is the first row of every causal attention matrix (1, 0, 0, ...), whatever the weights?
3. In the `small` preset a head has 64 channels. What is the attention scale, and what spread would raw scores of unit-variance queries and keys have?
4. The `tiny` preset has 4 query heads of 16 and one key/value head in each of its 2 layers. How many key and value numbers does one token need per layer, and for the whole model? How many would ordinary multi-head attention need?
5. `one_block.py --size tiny` reports 34,944 block parameters. Derive the number from the preset (width 64, 4 heads of 16, 1 key/value head, hidden 128).
6. A model with a learned position table of 1,024 rows meets a prompt of 1,500 tokens. What goes wrong, and why does the sinusoidal encoding at least produce numbers there?

<details><summary>Answer</summary>

1. The row's scaled scores are 1.414, 2.121, 1.414, 1.414 and nothing is masked (the last token sees all four). exp gives 4.113, 8.342, 4.113, 4.113, sum 20.681, so the weights are 0.199, 0.403, 0.199, 0.199. Output: 0.199 x (2, 1) + 0.403 x (0, 1) + 0.199 x (1, 1) + 0.199 x (1, 0) = (0.796, 0.801).
2. The first query may see only key 0; every other score is minus infinity, so the softmax puts weight exp(s) / exp(s) = 1 on it.
3. 1 / sqrt(64) = 0.125, and the raw scores would have a standard deviation of sqrt(64) = 8 (the `scaling.py` row for d = 64 shows 7.99).
4. Keys and values: 2 x 1 x 16 = 32 numbers per token and layer, 64 for both layers. With 4 key/value heads: 2 x 4 x 16 = 128 per layer, 256 in total, four times as many.
5. Attention: queries 64 x 64 = 4,096, output 64 x 64 = 4,096, key and value 64 x 16 = 1,024 each: 10,240. Gated MLP: 3 x 64 x 128 = 24,576. Two norm gains: 128. Total 10,240 + 24,576 + 128 = 34,944.
6. Positions 1,024 and later have no row in the table: the lookup fails (an index error), and even with a larger table those rows were never trained. The sinusoidal formula is defined for every position, so it produces values, although the model never saw them in training either. RoPE (Chapter 2) shares this property and encodes relative distance directly in the scores.

</details>

## Troubleshooting

- **`ModuleNotFoundError: No module named 'handmade'`.** You copied a script elsewhere. Run the scripts in place; each finds `handmade.py` in its own folder.
- **`SIZE must be one of ('tiny', 'small', 'full')`.** `SIZE` holds an unknown name; `export SIZE=small` or unset it.
- **Max diffs around 1e-3 instead of 1e-7.** You are on a GPU in reduced precision somewhere, or edited a dtype. These scripts compute in float32; rerun with `--device cpu` to compare.
- **No PNG appears.** `positions.py` writes to `runs/tutorial/$SIZE/foundations/`; check the path in its last line. It needs matplotlib, which `requirements.txt` installs.

## On your hardware

**Mac (Apple GPU).** Every script runs in a few seconds; `one_block.py` takes the longest (about 3 s on the CPU of an M4 Max). With `DEVICE=auto` the tensors live on `mps`, and only the last digits of the "max diff" lines change.

**Linux, NVIDIA DGX GB10 and RTX 4090.** Identical: the scripts are tiny, so the GPU brings no speed-up and the CPU output above is what you should see with `--device cpu`. With `DEVICE=auto` they run on `cuda`. If the "max diff" lines come out near 1e-3 instead of 1e-7 there, something enabled TF32 matrix multiplication (a reduced-precision float32 mode of NVIDIA GPUs that PyTorch leaves off by default); check `torch.backends.cuda.matmul.allow_tf32`.

## Recap

- A token embedding is a table lookup; position comes from a learned table, fixed sinusoids, or (in Gemma) RoPE, which rotates queries and keys the way sinusoidal encodings rotate between positions.
- Attention is `softmax(Q K^T / sqrt(d) + M) V`: queries match keys, the softmax turns scores into weights, values are averaged. You computed every number of it by hand.
- The 1/sqrt(d) scale keeps the score spread near 1 at every width; without it the softmax is nearly one-hot in wide models.
- The causal mask blocks future keys, so changing a later token never changes an earlier output.
- Multi-head attention splits the width into heads, attends per head, concatenates and projects; grouped- and multi-query attention share key/value heads, cutting weights and cached numbers.
- A block is `x + attention(norm(x))` then `x + mlp(norm(x))`, with RMSNorm and a gated GELU MLP; it keeps the shape `(B, T, d)`, and residuals keep the gradient well-behaved with depth.

Next: [Chapter 2 — The Gemma 3 architecture](02-architecture.md).
