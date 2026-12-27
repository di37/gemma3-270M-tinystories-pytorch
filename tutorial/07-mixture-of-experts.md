# Chapter 7 — Mixture of Experts

> You will replace some of your model's feed-forward layers with a team of experts and a router that sends each token to two of them, train it on exactly the data Chapter 4's dense model saw, and measure what changes: loss, speed, and how evenly the experts share the work.

**Time:** ~45 min reading, ~10 min running (tiny) or ~35 min (small).  **Needs:** Chapter 4 outputs (`runs/tutorial/$SIZE/pretrain/train_log.jsonl`, and the token files from Chapter 3). This chapter is a side branch: nothing later in the chain reads its outputs, so you can skip it and come back.

## Why this matters

In a dense transformer every token passes through every weight, so the only way to give the model more knowledge is to make every token more expensive. A **mixture of experts** (MoE) breaks that link: the model holds several feed-forward networks, the **experts**, and a small **router** sends each token to only a few of them. Total parameters grow with the number of experts; the compute per token grows only with the number of experts each token uses. Many of today's largest open models are built this way (Mixtral, DeepSeek-V3, Qwen-MoE and others). Gemma 3 itself is dense; this chapter adds MoE to it as an experiment, so you can see the mechanics, the failure mode they guard against, and the price, on a model you can train in minutes.

## The idea

**The feed-forward layer, multiplied.** Each Gemma 3 block is attention followed by a feed-forward network (FFN): a gated GELU MLP that widens the 256-wide hidden state of the small preset to 768 and back (Chapter 2). An MoE layer keeps the attention and replaces that one FFN by `n_experts` FFNs of the same design (possibly narrower), the experts. Attention mixes information between tokens; the FFN processes each token on its own, which is what makes it easy to route: every token can go to different experts.

**Routing with top-k gating.** The **router** is a single linear layer that gives each token one score (a logit) per expert. The token goes to the `top_k` experts with the highest scores, and their outputs are mixed with weights from a softmax over **only the chosen** logits, so the weights of a token sum to 1 whatever the number of experts (the Mixtral convention):

```text
logits  = W_router x                       (one score per expert)
chosen  = the top_k experts by logit
weights = softmax(logits of the chosen experts)
y       = sum over chosen experts e of weights_e * Expert_e(x)
```

`top_k = 1` is the Switch Transformer's choice (Fedus et al., 2021), `top_k = 2` is GShard's (Lepikhin et al., 2020) and Mixtral's. The gradient reaches the router through the mixing weights: an expert whose output lowers the loss gets its weight, and so its logit, pushed up.

**Total versus active parameters.** With 4 experts and top-2, each token uses 2 of 4 FFNs. If each expert is half as wide as the dense FFN (384 instead of 768), the two a token uses together have exactly the dense FFN's weights: the same compute per token, twice the FFN parameters in total. This repository counts both: **total** parameters (all experts) and **active** parameters (those one token passes through).

**Load balancing: the failure mode.** A router that starts with a slight preference for one expert sends it more tokens; that expert gets more gradient, gets better, and is preferred even more. Left alone, routing can **collapse** onto a few experts, and the others are wasted parameters. The standard fix is an auxiliary **load-balancing loss** added to the training loss (Switch Transformer):

```text
f_i  = fraction of the token-to-expert assignments that went to expert i   (counted, no gradient)
P_i  = mean router probability of expert i over the tokens                  (differentiable)
loss = n_experts * sum_i f_i * P_i
```

It is 1.0 when routing is perfectly even and grows as it concentrates (with top-2 over 4 experts, at most 2.0 when every token goes to the same two experts). The gradient flows through `P_i` and lowers the probability of overloaded experts. It is scaled by a small coefficient (`aux_loss_coef`, 0.01 by default) so it steers the router without fighting the language-modelling loss.

**The router z-loss.** Router logits can drift to large values, where a bf16 softmax loses precision and training can become unstable. The z-loss of ST-MoE (Zoph et al., 2022), `mean(logsumexp(logits)^2)`, penalises large logits; its coefficient is tiny (0.001 in this chapter).

**Capacity and dropping (not used here).** Large MoE systems spread experts over many GPUs and give each expert a fixed buffer per batch, its **capacity** (a capacity factor times the even share, for example 1.25 x tokens / experts). Tokens routed to a full expert are **dropped**: they skip the FFN and pass through on the residual connection. That keeps every device's work the same size. This repository runs on one device and has **no capacity limit**: every token is processed by every expert it chose, so nothing is dropped and the layer is exact (with one expert it reproduces the dense FFN, which a test checks). The price is uneven per-expert batch sizes, which is what the load-balancing loss keeps in check.

**Hybrid layers.** Not every block needs experts. GShard replaced every other FFN with an MoE layer; the default here (`layers: "every_other"`) does the same, so the small preset's 6 blocks become blocks 0, 2, 4 dense and blocks 1, 3, 5 MoE.

**Figure:** One MoE feed-forward layer: the router picks two experts per token and mixes their outputs

```mermaid
flowchart LR
    X["Hidden states (B, T, D), flattened to N tokens"] --> R["TopKRouter: logits = W x, pick top 2 experts per token"]
    R --> W["Mixing weights: softmax over the 2 chosen logits"]
    R --> E0["Expert 0: gated GELU MLP"]
    R --> E1["Expert 1: gated GELU MLP"]
    R --> E2["Expert 2: gated GELU MLP"]
    R --> E3["Expert 3: gated GELU MLP"]
    E0 --> S["Weighted sum per token"]
    E1 --> S
    E2 --> S
    E3 --> S
    W --> S
    S --> Y["Output (B, T, D)"]
    R --> L["Load-balancing loss and z-loss, added to the training loss"]
```

## Code tour

Code excerpts in this chapter leave out docstrings and type hints. The [`moe/`](../moe/__init__.py) package is self-contained: it depends on `block/` and `architecture/`, nothing there depends on it, and `build_model(cfg)` without MoE settings returns the plain dense `Gemma3Model`.

### `moe/config.py`: `MoEConfig`

A frozen dataclass with `n_experts`, `top_k` (default 1), `expert_hidden_dim` (default: the dense `hidden_dim`), `layers` (`"all"`, `"every_other"` or a list of block indices), `aux_loss_coef` (default 0.01) and `z_loss_coef` (default 0). `__post_init__` rejects impossible values (`top_k > n_experts`, negative coefficients, an unknown layer preset), and `from_dict` builds it from the `"moe"` entry a model config may carry.

### `moe/router.py`: `TopKRouter`

```python
def forward(self, x):
    logits = self.proj(x).float()
    top_logits, indices = torch.topk(logits, self.top_k, dim=-1)
    return RouterOutput(logits=logits, probs=torch.softmax(logits, dim=-1), indices=indices,
                        weights=torch.softmax(top_logits, dim=-1))
```

`proj` is a bias-free `Linear(emb_dim, n_experts)`. The logits are computed in float32, because small differences between them decide the routing. `probs` (over all experts) feeds the load-balancing loss; `weights` (over the chosen experts) mixes the outputs.

### `moe/losses.py`: the auxiliary losses

```python
def load_balancing_loss(probs, indices, n_experts):
    fraction = expert_load(indices, n_experts).to(probs.dtype)
    mean_prob = probs.mean(dim=0)
    return n_experts * torch.sum(fraction * mean_prob)

def router_z_loss(logits):
    return torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
```

`expert_load` counts the assignments per expert (a one-hot sum, so it has no gradient) and divides by their total; `load_imbalance(load)` is `max(load) x n_experts`, 1.0 for an even split and `n_experts` when one expert gets everything.

### `moe/layer.py`: `MoEFeedForward`

The layer flattens the hidden states to `(N, D)`, routes them, and runs each expert on its own tokens:

```python
def _dispatch(self, flat, route):
    out = torch.zeros_like(flat)
    for e, expert in enumerate(self.experts):
        token_idx, slot = torch.nonzero(route.indices == e, as_tuple=True)
        if token_idx.numel() == 0:
            continue
        weight = route.weights[token_idx, slot].unsqueeze(-1)
        y = expert(flat[token_idx]) * weight.to(flat.dtype)
        out = out.index_add(0, token_idx, y.to(out.dtype))
    return out
```

Every expert is a `block.feedforward.FeedForward` with `hidden_dim` replaced by `expert_hidden_dim`. After each forward pass the layer stores `last_stats` (an `MoEStats` with the load-balancing loss, the z-loss and the detached load), so the model can add the losses and you can read the load. The Python loop over experts, the `nonzero` (which waits for the GPU) and the gather and scatter make this layer slower than one dense FFN of the same compute; large systems use fused "grouped GEMM" kernels instead.

### `moe/block.py` and `moe/model.py`

`MoETransformerBlock` subclasses Chapter 2's `TransformerBlock` and swaps only `self.ff`, so attention, the four RMSNorms, the residuals, and even the KV-cached path of Chapter 6 are inherited unchanged. `MoEGemma3Model` subclasses `Gemma3Model`, replaces the chosen blocks, and adds the router losses to the loss when targets are given:

```python
def forward(self, input_ids, targets=None, *args, **kwargs):
    logits, loss = super().forward(input_ids, targets, *args, **kwargs)
    if loss is not None and (self.moe_config.aux_loss_coef or self.moe_config.z_loss_coef):
        loss = loss + self.router_loss().to(loss.dtype)
    return logits, loss
```

`router_loss()` averages each loss over the MoE layers (so the coefficient means the same whatever the number of MoE layers) and returns `aux_loss_coef x mean(aux) + z_loss_coef x mean(z)`. `build_model(cfg, moe=None)` returns `Gemma3Model` without MoE settings and `MoEGemma3Model` with them, and `count_parameters(model)` returns a `ParamCount(total, active)`: in each MoE layer the `n_experts - top_k` experts a token does not use count towards `total` but not `active`.

### The training script: same data, same schedule, same loop

[`tutorial/code/moe/train_moe.py`](code/moe/train_moe.py) trains the MoE variant through Chapter 4's own `training.PreTrainer`, with Chapter 4's preset config and seeds: weights are created after `torch.manual_seed(123)` and the data generator is reseeded with 42 right after, exactly as `PreTrainer.from_config` does, so the MoE model draws **the same batches in the same order** as your dense run, evaluates on the same batches, and follows the same learning-rate schedule. It changes three things, each for a fair or a short comparison:

- `--stop_at` ends the run early: the whole tiny run (400 micro-batches), but 1,000 of the small run's 5,000 (about 13 minutes on an M4 Max). The schedule still spans the full run, so at every step the learning rate equals the dense run's, and you compare the two at equal steps from the dense log rather than at their ends.
- The logged train and validation losses are the plain cross-entropy (`moe_stats.CrossEntropyEstimator` calls `Gemma3Model.forward` underneath), the number Chapter 4's log records; the router losses are logged separately.
- At every evaluation it also logs the training speed and, from forward hooks on every MoE layer (`moe_stats.LoadMeter`), the expert load and router losses averaged over the evaluation batches.

The default MoE is 4 experts, top-2, experts half as wide as the dense FFN, in every other block, with `aux_loss_coef` 0.01 and `z_loss_coef` 0.001. Outputs go to `runs/tutorial/$SIZE/moe/<name>/` (`train_log.jsonl`, `best_model_params.pt`, `summary.json`); a finished run is reported instead of repeated.

## Run it

Every command runs from the repository root. Set the size preset and the device once:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** The comparison reads Chapter 4's log, and the training needs Chapter 3's token files; this creates whatever is missing:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto pretrain --device "$DEVICE"
```

The outputs below come from the small preset on an Apple M4 Max; the dense numbers are from the small chain's pre-training log (`tutorial/code/rebuild.py --size small`).

### Routing by hand

[`router_demo.py`](code/moe/router_demo.py) routes 6 random tokens to 4 experts with an untrained top-2 router, then evaluates both auxiliary losses on four routings:

```bash
.venv/bin/python tutorial/code/moe/router_demo.py
```

```text
token 0: probs [0.30, 0.21, 0.30, 0.20] -> experts [2, 0] weights [0.5, 0.5]
token 1: probs [0.23, 0.16, 0.48, 0.13] -> experts [2, 0] weights [0.67, 0.33]
token 2: probs [0.20, 0.29, 0.17, 0.34] -> experts [3, 1] weights [0.54, 0.46]
token 3: probs [0.12, 0.54, 0.09, 0.25] -> experts [1, 3] weights [0.68, 0.32]
token 4: probs [0.23, 0.19, 0.30, 0.28] -> experts [2, 3] weights [0.52, 0.48]
token 5: probs [0.31, 0.20, 0.21, 0.27] -> experts [0, 3] weights [0.54, 0.46]
this router                  load [0.25, 0.167, 0.25, 0.333]  imbalance 1.33  aux loss 0.993  z-loss 1.97
even split                   load [0.25, 0.25, 0.25, 0.25]  imbalance 1.00  aux loss 1.000  z-loss 4.03
collapsed onto experts 0, 1  load [0.5, 0.5, 0.0, 0.0]  imbalance 2.00  aux loss 1.670  z-loss 6.22
collapsed, logits x 10       load [0.5, 0.5, 0.0, 0.0]  imbalance 2.00  aux loss 2.000  z-loss 400.00
```

Token 1's weights are 0.67 and 0.33, the softmax of only its two chosen logits (its probabilities over all four experts were 0.23 and 0.48 for those). The even split scores exactly 1.0. Collapsing onto two experts raises the aux loss to 1.67, and to its maximum of 2.0 once the router is also certain (logits x 10), while the z-loss explodes from 6 to 400: that is what the z-loss penalises. "This router" scores 0.993, slightly below 1, because its probabilities happen to be lowest where its load is highest; values near 1 mean balanced.

### Total and active parameters

```bash
.venv/bin/python tutorial/code/moe/count_params.py
```

```text
tiny: 2 blocks, MoE in blocks [1] (every other), dense feed-forward 64 -> 128
  dense                    total     6,503,168   active per token     6,503,168
  4 experts x 64, top-2    total     6,528,000   active per token     6,503,424
  8 experts x 128, top-1   total     6,675,712   active per token     6,503,680
small: 6 blocks, MoE in blocks [1, 3, 5] (every other), dense feed-forward 256 -> 768
  dense                    total    30,260,736   active per token    30,260,736
  4 experts x 384, top-2   total    32,033,280   active per token    30,263,808
  8 experts x 768, top-1   total    42,653,184   active per token    30,266,880
full: 18 blocks, MoE in blocks [1, 3, 5, 7, 9, 11, 13, 15, 17] (every other), dense feed-forward 640 -> 2048
  dense                    total   164,654,976   active per token   164,654,976
  4 experts x 1024, top-2  total   200,067,456   active per token   164,678,016
  8 experts x 2048, top-1  total   412,427,136   active per token   164,701,056
```

The model this chapter trains (4 experts x 384, top-2) has 1.77M more parameters than the dense small model but the same active count plus the routers (3 layers x 256 x 4 = 3,072 weights). Eight full-width experts with top-1 would hold 42.7M parameters for the same 30.3M active ones. The small preset's 25.7M embedding and output parameters dilute the effect; in the full model 8 experts top-1 would multiply the total by 2.5.

### The tests

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_moe.py
```

```text
...........                                                              [100%]
11 passed in 5.11s
```

They check, among other things, that one expert reproduces the dense FFN exactly, that the mixture equals the hand-computed weighted sum of the chosen experts, that the router receives a gradient from the aux loss, that the model's loss is the cross-entropy plus the weighted router losses, and the parameter counts above.

### Training speed

[`speed.py`](code/moe/speed.py) times 20 training micro-batches (forward, backward, AdamW step, after 3 untimed ones) of the dense model and of the MoE variant on the same batches, at your preset's batch and block size:

```bash
.venv/bin/python tutorial/code/moe/speed.py --size "$SIZE" --device "$DEVICE"
```

```text
[mps] dense           314.7 ms per micro-batch of 4096 tokens =   13,016 tokens/s
[mps] moe 4x top-2    417.3 ms per micro-batch of 4096 tokens =    9,817 tokens/s
[mps] the MoE model trains at 0.75x the dense model's speed
```

Same batches, the same active parameters, and still 25% slower: the cost of this simple dispatch (per expert a `nonzero`, a gather, two small matrix multiplications instead of one big one, and an `index_add`), plus the router and its losses. The same command on the tiny preset on the CPU measured 0.72x in one run and 0.88x in another: on a busy machine single timings move a lot. The absolute numbers were measured while other jobs shared the GPU (the small preset's notes quote about 20,500 tokens/s for the dense model on a quiet M4 Max); the ratio is what to look at.

### Train the MoE model, with and without load balancing

Two runs: the default (`aux_loss_coef` 0.01), and the same with the load-balancing loss switched off. The z-loss (0.001) is on in both, so the load-balancing loss is the only difference.

```bash
.venv/bin/python tutorial/code/moe/train_moe.py --size "$SIZE" --device "$DEVICE" --name aux
.venv/bin/python tutorial/code/moe/train_moe.py --size "$SIZE" --device "$DEVICE" --name no_aux --aux_loss_coef 0
```

```text
[moe] aux: {'n_experts': 4, 'top_k': 2, 'expert_hidden_dim': 384, 'layers': 'every_other', 'aux_loss_coef': 0.01, 'z_loss_coef': 0.001}
[moe] 32,033,280 parameters, 30,263,808 active per token; 1000 of 5000 micro-batches on mps
[logger] W&B not configured; logging to runs/tutorial/small/moe/aux/train_log.jsonl
Epoch 250: train loss 4.4198, val loss 4.4009
The current learning rate: 0.00100
...
Epoch 1000: train loss 3.2078, val loss 3.2037
The current learning rate: 0.00094
[moe] done in 13.3 min: val loss 3.2037, load imbalance per layer [1.041, 1.06, 1.051]; wrote runs/tutorial/small/moe/aux/summary.json
[moe] no_aux: {'n_experts': 4, 'top_k': 2, 'expert_hidden_dim': 384, 'layers': 'every_other', 'aux_loss_coef': 0.0, 'z_loss_coef': 0.001}
...
[moe] done in 10.8 min: val loss 3.2033, load imbalance per layer [1.151, 1.233, 1.111]; wrote runs/tutorial/small/moe/no_aux/summary.json
```

### Compare at equal steps

[`compare.py`](code/moe/compare.py) puts the dense log and both MoE runs side by side at every evaluation step they share:

```bash
.venv/bin/python tutorial/code/moe/compare.py --size "$SIZE"
```

```text
validation loss (cross-entropy) at equal steps ('-': that run has no evaluation there)
  step    dense      aux   no_aux
   250   4.4221   4.4009   4.4014
   500   3.7253   3.7180   3.7164
   750   3.4297   3.4216   3.4218
  1000   3.2120   3.2037   3.2033
aux: aux_loss_coef 0.01, z_loss_coef 0.001; 32,033,280 parameters (30,263,808 active); 1000 micro-batches on mps in 13.3 min, median 10,931 training tokens/s
   final: aux loss 1.0028, z-loss 0.3000, imbalance per MoE layer [1.041, 1.06, 1.051]
   MoE layer 0 load per expert [0.2468, 0.2361, 0.2568, 0.2603]
   MoE layer 1 load per expert [0.2608, 0.2651, 0.243, 0.2311]
   MoE layer 2 load per expert [0.2615, 0.2408, 0.2629, 0.2348]
no_aux: aux_loss_coef 0.0, z_loss_coef 0.001; 32,033,280 parameters (30,263,808 active); 1000 micro-batches on mps in 10.8 min, median 13,576 training tokens/s
   final: aux loss 1.0079, z-loss 0.2901, imbalance per MoE layer [1.151, 1.233, 1.111]
   MoE layer 0 load per expert [0.2291, 0.2365, 0.2877, 0.2467]
   MoE layer 1 load per expert [0.2651, 0.3082, 0.2137, 0.2131]
   MoE layer 2 load per expert [0.252, 0.2425, 0.2778, 0.2277]
```

What the numbers say, in order of confidence:

- **Same data, same compute per token, slightly lower loss.** At every shared step both MoE runs are below the dense model, by 0.021 nats at step 250 and 0.008 at step 1,000. The extra 1.77M feed-forward parameters help a little; the gap is small and shrinking over this short run, so do not read more into it than "at least as good per step".
- **The load-balancing loss does its job.** With it, the busiest expert of every MoE layer gets at most 6% more than an even share (imbalance 1.04 to 1.06; every expert between 23% and 26% of the assignments). Without it, the imbalance grows during training (from 1.15 at step 250 to 1.23 at step 1,000 in the middle MoE layer, whose expert 1 takes 30.8%). That is the start of the rich-get-richer drift; 1,000 micro-batches are not enough to collapse, and at this scale the loss does not suffer yet (3.2033 against 3.2037).
- **The aux loss itself sits near 1.0** in both runs (1.0028 and 1.0079): it is a weak signal near balance, which is why its coefficient can stay small. The z-loss settled at 0.29 to 0.30 in both runs, far from the 400 of the "certain collapse" demo.
- **The tokens/s column is not a fair speed comparison**: the two runs shared the GPU with other jobs to different degrees (no_aux even came out faster). Use `speed.py`, which measures both models back to back.

With `SIZE=tiny` the same commands run in about 1.5 minutes each on the CPU, and a rerun reproduces every number exactly (the tutorial checker's run matched an earlier one to the last digit: validation loss 8.3091, imbalance 1.102). The tiny model learns so little in 400 micro-batches (validation loss about 8.3) that its comparison is a smoke test: there the MoE runs trail the dense model by 0.01 to 0.03 nats, with only 64-wide experts in a single MoE layer, and the aux loss again halves the excess over an even split (imbalance 1.10 against 1.20).

### Which expert gets which token

[`sample_moe.py`](code/moe/sample_moe.py) loads the trained `aux` run, prints the two experts each MoE block picked for every token of one sentence, and samples a story with the KV cache from Chapter 6 (the MoE blocks inherit the cached path):

```bash
.venv/bin/python tutorial/code/moe/sample_moe.py --size "$SIZE" --device "$DEVICE" --name aux
```

```text
experts chosen per token (block 1, block 3, block 5):
  'L'        [3, 2]  [3, 2]  [3, 0]
  'ily'      [0, 3]  [1, 3]  [1, 0]
  ' saw'     [2, 3]  [2, 1]  [3, 1]
  ' a'       [3, 1]  [3, 0]  [3, 2]
  ' big'     [2, 3]  [0, 1]  [2, 3]
  ' dog'     [2, 1]  [1, 3]  [0, 3]
  '.'        [0, 3]  [2, 1]  [3, 0]
  ' She'     [0, 3]  [3, 0]  [0, 3]
  ' said'    [3, 1]  [0, 2]  [2, 0]
  ','        [0, 2]  [1, 2]  [3, 2]
  ' "'       [3, 0]  [0, 3]  [3, 0]
  'Hello'    [2, 3]  [2, 3]  [0, 3]
  ','        [0, 2]  [0, 3]  [3, 2]
  ' dog'     [2, 1]  [3, 1]  [0, 1]
  '!"'       [1, 3]  [1, 2]  [3, 1]
...
story (120 new tokens, ended with <|endoftext|>: False):
Once upon a time, there was a little girl named Lily. Her mommy felt warm and loved to play. One day, she saw a big, red and her mommy said, "Can I forgive you doing it."
...
```

(Produced with `--device cpu`.) Look at the repeated tokens. In block 1, the first MoE layer, both " dog" tokens go to experts [2, 1] and both commas to [0, 2]: this early, the hidden state is still mostly the token itself, so routing is mostly by token identity. In block 3 the two " dog" tokens already go to different experts ([1, 3] and [3, 1]), and so do the commas: deeper layers route by context. There is no "noun expert" or "punctuation expert" with a human-readable job; with only 1,000 micro-batches of training the specialisation is weak, and the load-balancing loss keeps every expert busy. The story itself reads like the dense model's at a similar loss, and it was generated with the KV cache of Chapter 6 through the inherited cached path.

## Experiments

**Switch-style routing: 8 full-width experts, top-1.** With `--top_k 1` the expert width defaults to the full dense width, so a token still passes through one dense-sized FFN, but the layer holds 8 of them. A short run (250 micro-batches, about 2 minutes on the small preset) is enough to compare it with the others at step 250:

```bash
.venv/bin/python tutorial/code/moe/train_moe.py --size "$SIZE" --device "$DEVICE" --name switch8 --n_experts 8 --top_k 1 --stop_at 250
.venv/bin/python tutorial/code/moe/compare.py --size "$SIZE"
```

```text
[moe] switch8: {'n_experts': 8, 'top_k': 1, 'expert_hidden_dim': 768, 'layers': 'every_other', 'aux_loss_coef': 0.01, 'z_loss_coef': 0.001}
[moe] 42,653,184 parameters, 30,266,880 active per token; 250 of 5000 micro-batches on mps
[moe] done in 1.7 min: val loss 4.3609, load imbalance per layer [1.113, 1.323, 1.318]; wrote runs/tutorial/small/moe/switch8/summary.json
validation loss (cross-entropy) at equal steps ('-': that run has no evaluation there)
  step    dense      aux   no_aux  switch8
   250   4.4221   4.4009   4.4014   4.3609
   500   3.7253   3.7180   3.7164        -
   750   3.4297   3.4216   3.4218        -
  1000   3.2120   3.2037   3.2033        -
...
switch8: aux_loss_coef 0.01, z_loss_coef 0.001; 42,653,184 parameters (30,266,880 active); 250 micro-batches on mps in 1.7 min, median 17,545 training tokens/s
   final: aux loss 1.0051, z-loss 0.3522, imbalance per MoE layer [1.113, 1.323, 1.318]
...
```

At step 250 the 8-expert model is 0.061 nats below the dense model and 0.040 below the 4-expert top-2 model: 12.4M more parameters at the same active size. Its load is less even (imbalance up to 1.32 with the same 0.01 coefficient: 8 experts are harder to balance than 4, and one choice per token gives the router less room). It also trained faster than the dense model's speed measurement above, a reminder that throughput on a shared GPU says more about the other jobs than about the model. Try `--layers all` next, or `--aux_loss_coef 0.1` to see how hard the balancing loss can push.

## Exercises

1. A model has 8 experts per MoE layer, top-2, experts as wide as the dense FFN, in every block. How do its active FFN parameters compare with the dense model's, and its total FFN parameters?
2. Why is the mixing-weight softmax taken over the chosen experts only, and what would change if it were taken over all experts?
3. The load-balancing loss multiplies `f_i`, which has no gradient, by `P_i`, which has one. Why not just penalise `f_i` directly?
4. Your MoE run reaches the dense model's loss at equal steps but trains at 0.7x its speed. Is MoE a loss here? What would have to change for it to win?
5. This repository never drops tokens. Name one advantage and one cost of that choice compared with a capacity factor of 1.25.

<details><summary>Answer</summary>

1. Each token uses 2 experts of full width, so its active FFN parameters (and FFN compute) are twice the dense model's. The total FFN parameters are 8 times the dense FFN's. To keep active compute equal with top-2 you would halve the expert width, as this chapter does.
2. With a softmax over the chosen experts the two weights always sum to 1, so the output scale of the layer is the same as a dense FFN's whatever `n_experts` is, and the experts not chosen do not dilute it. A softmax over all experts would give the chosen ones weights that sum to less than 1 (for example 0.48 + 0.23 = 0.71 for token 1 of the demo), shrinking the output, and the shrinkage would grow with the number of experts. (Switch Transformer with top-1 does use the full softmax probability as the weight; it is a design choice.)
3. `f_i` comes from `topk`, a hard choice that has no gradient, so a penalty on `f_i` alone could not change the router. `P_i` is the router's own probability and is differentiable; multiplying by `f_i` makes the gradient push hardest on the probabilities of the experts that are already overloaded.
4. Not necessarily: you got the same loss from the same compute per token with more parameters, and the slowdown comes from this implementation (a Python loop over experts, `nonzero` synchronisations, small matrix multiplications). MoE wins when the extra parameters buy a lower loss than a dense model of the same speed, which needs longer training (to fill the extra capacity), more experts, and an efficient kernel; at scale on many GPUs, expert parallelism also spreads the parameters over devices.
5. Advantage: the layer is exact and deterministic, every token gets the experts it chose, and one expert reproduces the dense layer (easy to test). Cost: per-expert batch sizes are uneven, so on several devices the busiest expert sets the pace and memory per expert is unbounded; with a capacity limit every expert's work has a fixed size, at the price of dropped tokens when the router is unbalanced.

</details>

## Troubleshooting

- **`[moe] runs/tutorial/<size>/moe/aux/summary.json exists, skipped (--force trains again)`.** The run finished earlier; its summary is printed. Pass `--force` to train again from scratch (there is no resume for this side branch).
- **`top_k (5) cannot exceed n_experts (4)`, `layers must be one of ('all', 'every_other') or a list of indices`.** `MoEConfig` validates its settings; fix the flag.
- **`compare.py` stops with `no finished run under runs/tutorial/<size>/moe`.** Run `train_moe.py` first; the comparison only reads finished runs.
- **The loss looks higher than the dense log's.** Compare the cross-entropy columns (`train_loss`, `val_loss`), not `batch_loss`: during training the loss that is back-propagated includes the router losses (about 0.01 x 1.0 + 0.001 x the z-loss), and `batch_loss` is that loss divided by the gradient-accumulation steps.
- **Different numbers on the Apple GPU from run to run.** The batches are identical, but GPU arithmetic is not bit-for-bit repeatable; on the CPU the tiny run reproduces every number.

## On your hardware

**Mac (Apple GPU).** Measured on an M4 Max with other jobs sharing the machine: each small MoE run took 11 to 13 minutes for 1,000 micro-batches on the Apple GPU, each tiny run 1.5 to 2 minutes on the CPU. The MoE model trained at 0.72x to 0.88x the dense model's speed, on either device, with this implementation.

**Linux, NVIDIA DGX GB10.** To run the comparison at the full size, pass `--size full` and a `--stop_at` you can afford (the full preset's schedule spans 150,000 micro-batches, and its evaluation alone costs 2 x 500 forward passes every 500 micro-batches). Memory: the 4 x 1,024, top-2 variant has 200.1M parameters against 164.7M dense; with the default `autocast` precision (16 bytes per parameter for weights, gradients and AdamW states) that is 3.2 GB against 2.6 GB before activations, and the activations grow only slightly (the router logits). Watch `nvidia-smi` for the real figure. No NVIDIA timings were measured for this chapter; run `speed.py --size full` to get yours.

**Linux, RTX 4090 (24 GB).** The same commands; the full MoE variant fits comfortably. Expect the same qualitative result as on the Mac: equal or slightly better loss per step, lower tokens per second with this simple dispatch loop.

## Recap

- An MoE layer replaces one FFN with `n_experts` FFNs and a router that sends each token to `top_k` of them, mixing their outputs with a softmax over the chosen logits.
- Total parameters grow with the number of experts, active parameters with `top_k` and the expert width; 4 experts of half width with top-2 keep the active count equal to the dense model's.
- Without help, routing can collapse; the Switch load-balancing loss `n_experts x sum f_i P_i` (1.0 when even) and the ST-MoE z-loss keep it balanced and numerically tame. No capacity limit here: no token is ever dropped.
- `moe/` adds `TopKRouter`, `MoEFeedForward`, `MoETransformerBlock` and `MoEGemma3Model` without changing the dense model; `build_model` and `count_parameters` tie them together.
- Trained on exactly Chapter 4's batches with the same schedule, the 4-expert, top-2 model matched the dense model per step (0.008 nats lower at step 1,000) at 0.75x its training speed; the aux loss kept every expert within 6% of an even share, and without it the imbalance drifted up to 1.23.

Next: [Chapter 8 — Supervised fine-tuning](08-sft.md).
