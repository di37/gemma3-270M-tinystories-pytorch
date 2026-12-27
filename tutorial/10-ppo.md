# Chapter 10 — RLHF with PPO

> You will run PPO on your own SFT model and reward model, take one step apart from prompt to gradient, and learn to read the log well enough to spot the reward hacking that the `small` run shows.

**Time:** ~60 min reading, ~10 min running on `tiny` (the PPO stage on `small` takes about 13 min on an Apple M4 Max GPU). **Needs:** Chapter 8 and 9 outputs (`runs/tutorial/$SIZE/sft/sft_model.pt` and `runs/tutorial/$SIZE/reward_model/reward_model.pt`).

## Why this matters

After Chapter 8 your model follows the prompt template, and after Chapter 9 you have a reward model that gives any (prompt, story) pair a score. Supervised fine-tuning can only copy stories that already exist. Reinforcement learning from human feedback (RLHF) lets the model write its own stories and then nudges it towards the ones the reward model scores higher.

PPO (Proximal Policy Optimization, Schulman et al. 2017) is the classic algorithm for this step, the one InstructGPT used. It has more moving parts than anything else in this repository: three models, a value head, a KL penalty, GAE, clipping, and optionally an entropy bonus. Each part exists to stop one specific failure. If you know which failure each part prevents, you can read a PPO log and say what went wrong. You will need that: the `small` chain's PPO run raised the reward-model score more than four-fold while the stories got worse at the one thing the reward model cannot fake.

## The idea

A few words first. The **policy** is the model you are training; it starts as a copy of your SFT model. An **action** is one generated token. A **rollout** is a batch of prompts plus the responses the policy sampled for them, together with everything recorded about them at sampling time.

[`06_ppo.py`](../06_ppo.py) only parses the command line and calls `PPOTrainer.from_args(args).fit()`. The work happens in `PPOTrainer.train_step` in [`alignment/trainers/ppo.py`](../alignment/trainers/ppo.py), which does this once per step:

1. **Pick prompts.** Take the next `batch_size` prompts from the pool.
2. **Sample.** The policy writes a response to each prompt, stopping at `<|endoftext|>` or after `max_new_tokens`.
3. **Score.** The frozen reward model gives each full response one number.
4. **Record.** Store the policy's log-probabilities of the sampled tokens (the "old" log-probs), the frozen reference model's log-probs of the same tokens, and the value head's estimates.
5. **Shape the reward.** Every response token gets a small penalty for drifting from the reference model; the last token also gets the reward-model score.
6. **Estimate advantages.** GAE turns those per-token rewards and the value estimates into an advantage for each token: how much better this token turned out than the value head expected.
7. **Update.** Take `ppo_epochs` gradient steps on the clipped PPO loss, reusing the same rollout.

**Figure:** One PPO step in `PPOTrainer.train_step`: sampling, scoring and recording happen without gradients, then the same rollout drives `ppo_epochs` updates

```mermaid
flowchart LR
  P[Next batch_size prompts] --> S[Policy samples responses]
  S --> R[Reward model scores each response]
  S --> L[Old log-probs, reference log-probs, values]
  R --> K[KL-shaped per-token rewards]
  L --> K
  K --> G[GAE advantages and returns]
  G --> U[ppo_epochs clipped updates]
  U --> N[Next step]
```

There are three models in memory. The **policy** (trained), the **reference** (a frozen copy of the SFT model, used only for the KL penalty) and the **reward model** (frozen). The value head is a single `Linear(emb_dim, 1)` on top of the policy.

### Why a KL penalty

The reward model was trained on human-written stories and their damaged versions (Chapter 9). It has never seen what a policy produces after hundreds of RL updates. Left alone, the policy will find text that scores high but is not a good story. The **KL divergence** measures how different two probability distributions are; it is zero when they agree. The KL penalty charges the policy for every token where its log-probability differs from the reference model's, so a high score has to be earned close to what the SFT model would write.

### Why advantages and a value head

The reward arrives only at the end of the response. If you gave every token the same final score, a good token in a bad story would be punished. The value head learns to predict, at every position, the reward still to come. The **advantage** of a token is then "what actually happened" minus "what the value head expected", which gives each token its own credit.

### Why clipping

The update reuses a rollout that was sampled by the policy as it was before the update. After one gradient step the policy is already different, so the old samples are slightly stale. PPO measures the change per token with the ratio `new probability / old probability` and stops pushing once that ratio leaves the band `[1 - clip_eps, 1 + clip_eps]`. That keeps each step small enough that the old samples are still a fair guide.

### Why an entropy bonus (optional)

The **entropy** of the next-token distribution, `H = -sum_v pi(v) log pi(v)`, is high when the policy spreads its probability over many tokens and low when it is sure. RL tends to sharpen a policy until it writes the same few stories (entropy collapse). Subtracting `entropy_coef * H` from the loss pays the policy a little for staying spread out. It is off by default (`entropy_coef` 0.0), and then not even computed.

## Code tour

Code excerpts in this chapter leave out the Google-style docstrings; `...` marks where one was. The PPO pieces live in four small modules: [`alignment/rl/rollout.py`](../alignment/rl/rollout.py) (prompts, packing, log-probs, scores), [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) (generation), [`alignment/rl/ppo.py`](../alignment/rl/ppo.py) (the PPO maths) and [`alignment/rl/masked.py`](../alignment/rl/masked.py) (averages over response tokens), plus [`alignment/rl/entropy.py`](../alignment/rl/entropy.py) for the bonus. `PPOTrainer` ties them together, and its base class `BaseTrainer` ([`alignment/trainers/base.py`](../alignment/trainers/base.py)) runs the step loop, the logging and the periodic saves that every stage shares. The small scripts this section runs take no size preset and need no checkpoint; run them from the repository root.

### Prompts: every prompt gets a turn

[`alignment/rl/setup.py`](../alignment/rl/setup.py) `load_prompts` reads `num_prompts` records from the Instruct train file, after skipping the first `prompt_skip` (40,000) records that SFT and the reward model used, and drops prompts too long to leave room for `max_new_tokens`. [`alignment/rl/rollout.py`](../alignment/rl/rollout.py) `select_prompts` then walks through the pool in order:

```python
def select_prompts(prompts: list[T], step: int, batch_size: int) -> list[T]:
    ...
    start = (step * batch_size) % len(prompts)
    return [prompts[(start + i) % len(prompts)] for i in range(batch_size)]
```

`PPOTrainer.train_step` calls it with `step - 1`, so the first step gets prompts 0–7, the second 8–15, and so on, wrapping at the end. The `small` preset has 1,000 prompts and 8 per step, so its 100 steps see 800 different prompts; `full` has 5,000 prompts and 500 steps, 4,000 prompts, none repeated.

### Sampling: batched, to end-of-text, with or without the KV cache

[`alignment/rl/sampling.py`](../alignment/rl/sampling.py) `generate` samples with temperature and top-k. By default (`"use_kv_cache": false` in every preset) it re-runs the model over the whole sequence for every new token. Prompts have different lengths, so the batch is right-padded and each row reads the logits at its own last real position; causal attention means a row never looks at the padding to its right. A row is finished once it samples `<|endoftext|>` (id 50256); the loop stops when every row is finished or after `max_new_tokens`.

With `"use_kv_cache": true` the same function takes the cached path you built in Chapter 6: the prompts are left-padded, run once into a `ModelCache`, and each new token runs through the model once. Both paths draw the same random numbers in the same order, so on the CPU a seeded run returns the same tokens. Sampling is most of a PPO step (93% in the `small` run), so this switch is the biggest speed knob you have; Experiment 2 measures it.

[`alignment/rl/rollout.py`](../alignment/rl/rollout.py) `pack` puts prompt and response into one tensor with two masks:

```
input_ids       [P P P R R R .]
attention_mask  [1 1 1 1 1 1 0]
action_mask       [0 0 1 1 1 0]      one shorter: position t holds the log-prob of token t+1
```

The `action_mask` marks the positions that *produced* response tokens. Every per-token quantity in PPO (log-probs, values, rewards, advantages) has this shape, `(B, T-1)`, and every average is taken over the mask.

### Log-probs, always in float32

On a GPU, forward passes run under bf16 autocast, so the logits come out in bfloat16. `token_logprobs` upcasts before the log-softmax:

```python
def token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    ...
    logprobs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return logprobs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
```

[`tutorial/code/ppo/bf16_ratio.py`](code/ppo/bf16_ratio.py) shows why the `.float()` matters:

```bash
.venv/bin/python tutorial/code/ppo/bf16_ratio.py
```

```
1.0
1.003000020980835
largest log-prob error in bf16: 0.07118034362792969
```

bfloat16 keeps about 3 significant digits; next to 1.0 the gap between representable numbers is 0.0078. A ratio of 1.003, a typical size for one PPO update, rounds to exactly 1.0, so the update would look like it changed nothing. And a log-softmax over 50,257 entries in bf16 is off by up to 0.07, a ratio error of about 7%: larger than the change PPO is trying to measure. So the matrix multiplications run in bf16 for speed and the log-softmax in float32 for accuracy.

### Collecting the rollout

`PPOTrainer.collect_rollout` samples, then records everything under `torch.no_grad()`:

```python
ctx = self.runtime.autocast()
batch, responses, gen = sample_batch(self.policy.lm, prompts, sampling_settings(self.cfg),
                                     self.runtime.device, ctx)
ids = batch["input_ids"]
with ctx:
    logits, values = self.policy(ids)
rollout = {
    **batch,
    "old_logprobs": token_logprobs(logits, ids),
    "old_values": values[:, :-1].float(),       # value of the state before each action
    "ref_logprobs": sequence_logprobs(self.models.reference, ids, ctx),
    "scores": reward_scores(self.models.reward_model, batch, ctx),
}
```

`sampling_settings` reads `max_new_tokens`, `temperature`, `top_k` and the optional `top_p` and `use_kv_cache` from the config. `self.models` is an `RLModels` ([`alignment/rl/setup.py`](../alignment/rl/setup.py)): the policy, the frozen reference and the frozen reward model, loaded together. The reward model reads each sequence's last real token (`attention_mask` tells it where that is) and returns one float32 score per row.

### KL-shaped rewards

[`alignment/rl/ppo.py`](../alignment/rl/ppo.py) `kl_shaped_rewards`:

```python
rewards = -kl_coef * (logprobs - ref_logprobs) * action_mask
rows = torch.arange(rewards.size(0), device=rewards.device)
bonus = torch.zeros_like(rewards)
bonus[rows, last_action_index(action_mask)] = scores.to(rewards.dtype)
return rewards + bonus
```

In words: a token the policy now likes more than the reference did (`logprobs > ref_logprobs`) costs `kl_coef` times the difference; a token it likes less earns a little. The reward-model score is added on the last response token only. `kl_coef` is 0.05 in every preset.

### GAE, by hand

**GAE** (Generalised Advantage Estimation) computes each token's advantage from right to left:

```
delta_t = r_t + gamma * V_{t+1} - V_t
A_t     = delta_t + gamma * lam * A_{t+1}
```

`delta_t` is the one-step surprise: the reward you got plus the value of where you landed, minus the value you expected. `A_t` adds up the surprises from here to the end, each further one shrunk by `gamma * lam`. After the last response token there is no next state, so `V_{t+1}` and `A_{t+1}` are 0. With `gamma` 1.0 and `lam` 0.95 (every preset) the reward is not discounted, but later surprises count a little less, which lowers the variance.

[`tutorial/code/ppo/gae_walk.py`](code/ppo/gae_walk.py) runs the repository's own `kl_shaped_rewards`, `gae` and `masked_whiten` on one sequence with one prompt position and three response tokens (policy log-probs `[-1.0, -2.0, -0.5]`, reference `[-1.2, -1.5, -0.5]`, score 2.0, values `[0.5, 1.0, 1.5]`):

```bash
.venv/bin/python tutorial/code/ppo/gae_walk.py
```

```
rewards    tensor([[ 0.0000, -0.0100,  0.0250,  2.0000]])
advantages tensor([[0.0000, 1.4400, 1.0000, 0.5000]])
returns    tensor([[0.0000, 1.9400, 2.0000, 2.0000]])
whitened   tensor([[-0.0000,  1.1979,  0.0521, -1.2500]])
```

Check it by hand:

- Rewards. Token 1: `-0.05 * (-1.0 - (-1.2)) = -0.01`. Token 2: `-0.05 * (-2.0 - (-1.5)) = +0.025`. Token 3: no KL difference, plus the score 2.0.
- Token 3 (last): `delta = 2.0 + 0 - 1.5 = 0.5`, so `A = 0.5`.
- Token 2: `delta = 0.025 + 1.5 - 1.0 = 0.525`, so `A = 0.525 + 0.95 * 0.5 = 1.0`.
- Token 1: `delta = -0.01 + 1.0 - 0.5 = 0.49`, so `A = 0.49 + 0.95 * 1.0 = 1.44`.
- Returns are `A + V`: 1.94, 2.0, 2.0. They are the targets the value head is trained towards.

### Whitening

`prepare_advantages` passes the advantages through `masked_whiten` ([`alignment/rl/masked.py`](../alignment/rl/masked.py)), which shifts and scales them to mean 0 and standard deviation 1 over all response tokens in the batch. Two consequences. The size of the policy update no longer depends on the reward model's scale. And signs become relative: in the example the last token's advantage was +0.5, but it was the smallest of the three, so after whitening it is -1.25. In a real batch, "better than the other tokens in this batch" is pushed up and "worse" is pushed down.

### The clipped losses

`ppo_policy_loss` (per token, then averaged over the mask):

```python
ratio = torch.exp(logprobs - old_logprobs)
unclipped = -advantages * ratio
clipped = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
loss = masked_mean(torch.maximum(unclipped, clipped), mask)
```

Taking the maximum of two negated terms is the same as taking the minimum of the two objectives: the pessimistic one. [`tutorial/code/ppo/clip_demo.py`](code/ppo/clip_demo.py) feeds it four tokens with `clip_eps` 0.2, then the value loss below with one token:

```bash
.venv/bin/python tutorial/code/ppo/clip_demo.py
```

```
ratio 1.1  A +1  ->  loss -1.10  clipped 0
ratio 1.5  A +1  ->  loss -1.20  clipped 1
ratio 0.9  A -1  ->  loss +0.90  clipped 0
ratio 0.5  A -1  ->  loss +0.80  clipped 1
all four: loss -0.150  clipfrac 0.50
value loss: 0.5
```

Read each row. A good token (`A = +1`) whose probability went up 10% is still rewarded in full (-1.10). Once it has gone up 50%, the loss is capped at -1.20: the clipped term is a constant, so its gradient is zero and PPO stops pushing that token further. The same holds in the other direction for a bad token whose probability already fell to half. `clipfrac` is the share of tokens whose ratio left the band.

`ppo_value_loss` clips the value head the same way, around the values recorded in the rollout (`value_clip` 0.2):

```python
clipped = old_values + torch.clamp(values - old_values, -clip, clip)
return 0.5 * masked_mean(torch.maximum((values - returns) ** 2, (clipped - returns) ** 2), mask)
```

With an old value of 0.0, a new value of 2.0 and a return of 1.0, the unclipped error is `(2 - 1)^2 = 1`, the clipped value is 0.2 and its error is `(0.2 - 1)^2 = 0.64`; the larger one is kept, so the loss is `0.5 * 1 = 0.5`, the last line above.

### ppo_epochs, and the entropy bonus

`ppo_update` in [`alignment/rl/ppo.py`](../alignment/rl/ppo.py) runs `ppo_epochs` (2) full gradient steps on the same rollout. On the first pass the policy is exactly the one that sampled, so every ratio is 1.0 and nothing is clipped; on the second pass the ratios have moved and clipping can act. The body of one pass:

```python
loss = pg_loss + cfg["vf_coef"] * v_loss
stats = {"policy_loss": pg_loss, "value_loss": v_loss, "clipfrac": clipfrac,
         "approx_kl": masked_mean(rollout["old_logprobs"] - logprobs.detach(), mask)}
if coef > 0:
    stats["entropy"] = masked_entropy(logits, mask)
    loss = loss - coef * stats["entropy"]
optimizer.zero_grad(set_to_none=True)
loss.backward()
clip_grad_norms(policy, cfg["grad_clip"], optimizer)
optimizer.step()
```

`coef` is `entropy_coef(cfg)` from [`alignment/rl/entropy.py`](../alignment/rl/entropy.py): the config's `"entropy_coef"`, 0.0 when absent, and a `ValueError` if negative. `masked_entropy` computes `token_entropy` of the full 50,257-way distribution in float32 at every position and averages it over the response tokens. Note that the logged `policy_loss` does not include the bonus; it is logged on its own as `entropy`, and only when the bonus is on.

### The value head reads detached hidden states

This is the most important design choice in this PPO. `PolicyWithValue.forward` in [`alignment/models/policy.py`](../alignment/models/policy.py):

```python
hidden = self.lm.hidden_states(input_ids)
values = float32_head(self.value_head, hidden.detach())   # detach: critic never trains the LM
return self.lm.logits(hidden), values
```

`Gemma3Model.hidden_states` runs the transformer up to the final RMSNorm and `Gemma3Model.logits` applies the output layer, so one transformer pass produces both the logits and the values. But the value head sees `hidden.detach()`, so the value loss can train only the head. Without the detach the two losses fight over the shared weights: the policy loss uses whitened advantages, so its gradient has the same size whatever the reward scale, while the value loss is a squared error in reward units, so its gradient grows with the reward scale. Let it into the transformer and it can rebuild the shared weights to predict returns instead of the next word. You will measure this on your own models in "Run it".

The price of the detach: the value head is only a linear probe on features learned for next-word prediction, so its estimates are rougher. That is why it gets its own, larger learning rate.

### Two gradient clips

The detach keeps the value loss out of the language model's gradient, but one more path connects them: gradient clipping. `clip_grad_norm_` computes one norm over every parameter it is given and, if that norm is above `grad_clip`, scales all of those gradients down by the same factor. With one clip over `policy.parameters()`, a large value-head gradient raises the shared norm and shrinks the language model's step. So `clip_grad_norms` clips the two parts separately:

```python
def clip_grad_norms(policy: PolicyWithValue, max_norm: float,
                    optimizer: torch.optim.Optimizer | None = None) -> tuple[float, float]:
    ...
    lm_norm = clip_grad_norm_(optimizer, policy.lm.parameters(), max_norm)
    value_norm = clip_grad_norm_(optimizer, policy.value_head.parameters(), max_norm)
    return float(lm_norm), float(value_norm)
```

`clip_grad_norm_` here is the one from [`core/precision.py`](../core/precision.py): with `"precision": "bf16_master"` (Chapter 4) it clips the optimizer's float32 master gradients, otherwise the parameters' own.

### Two learning rates

`PPOTrainer.setup_optimization` gives AdamW two parameter groups:

```python
self.optimizer = self.adamw([{"params": self.policy.lm.parameters(), "lr": self.cfg["learning_rate"]},
                             {"params": self.policy.value_head.parameters(), "lr": self.cfg["value_lr"]}])
```

In `full` the language model moves at 2e-6 (it is already good, and RL steps must be tiny) and the freshly initialised value head at 1e-4, fifty times more. The `tiny` and `small` presets use 10x both (2e-5 and 1e-3), so that a 100-step run on a small model shows visible change. That choice has a cost, as you are about to see.

## Run it

Every command runs from the repository root. Set the preset and the device:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

### Before you start

PPO reads your SFT model and your reward model. If you skipped Chapters 8 or 9 (or their files are gone), this replays the chain up to the reward model; it skips every stage whose output exists:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto reward_model --device "$DEVICE"
```

```
[rebuild] pretrain: runs/tutorial/small/pretrain/best_model_params.pt exists, skipped (--force runs it again)
[rebuild] sft: runs/tutorial/small/sft/sft_model.pt exists, skipped (--force runs it again)
[rebuild] reward_model: runs/tutorial/small/reward_model/reward_model.pt exists, skipped (--force runs it again)
```

### The PPO stage of the chain

This is the chain's PPO command, the one `tutorial/code/rebuild.py --print` lists:

```bash
.venv/bin/python 06_ppo.py --config config/sizes/$SIZE/ppo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo/ppo_policy.pt --device "$DEVICE"
```

With `SIZE=tiny` on the CPU (20 steps of 4 prompts, 64 new tokens) it printed:

```
[runtime] device=cpu dtype=float32 (weights float32)
[data] 200 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to runs/tutorial/tiny/ppo/ppo_log.jsonl
step 1/20 | reward +1.177 | kl 0.000 | policy_loss -0.0007 | value_loss 0.4261 | clipfrac 0.000 | len 60 | eos 0.50 | gen 70 tokens/s | 4.1s/step
step 2/20 | reward -0.048 | kl 0.008 | policy_loss -0.0004 | value_loss 0.4859 | clipfrac 0.000 | len 48 | eos 0.50 | gen 41 tokens/s | 5.7s/step
...
step 10/20 | reward +0.523 | kl 0.038 | policy_loss -0.0003 | value_loss 0.3956 | clipfrac 0.000 | len 48 | eos 0.75 | gen 96 tokens/s | 2.6s/step
[saved] runs/tutorial/tiny/ppo/ppo_policy.pt at step 10
...
step 19/20 | reward +0.501 | kl 0.049 | policy_loss -0.0003 | value_loss 0.3469 | clipfrac 0.000 | len 28 | eos 1.00 | gen 65 tokens/s | 2.0s/step
step 20/20 | reward +0.684 | kl 0.091 | policy_loss -0.0003 | value_loss 0.4770 | clipfrac 0.000 | len 52 | eos 0.50 | gen 190 tokens/s | 1.3s/step
[saved] runs/tutorial/tiny/ppo/ppo_policy.pt at step 20
```

The run saves `ppo_policy.pt` every `save_every` steps and at the end, and writes one JSON line per step to the config's `log_path`. On the CPU the reward, KL and loss columns repeat exactly when you run it again (this run matched an earlier one to every printed digit); the timing columns depend on what else the machine is doing (these steps took 1.3–5.7 s on a busy machine, under 1 s on an idle one). On an Apple GPU expect slightly different numbers from run to run: bf16 sums on `mps` are not bit-for-bit repeatable, and in sampling a tiny difference can change which token is drawn.

### Reading the columns

**Table:** The columns of a PPO log line, and what a healthy run looks like

| Column | What it is | Healthy run |
|---|---|---|
| `reward` | Mean reward-model score of this batch's responses (without the KL penalty) | Noisy, but trending up over tens of steps |
| `kl` | Per response, the sum over its tokens of `log pi - log pi_ref`, averaged over the batch | Starts at 0, grows slowly; a steady climb means the policy is walking away from the SFT model |
| `policy_loss` | The clipped surrogate | Close to 0 always; not a progress measure |
| `value_loss` | The clipped value loss | Falls early as the value head learns, then stays low |
| `clipfrac` | Share of response tokens whose ratio left `[0.8, 1.2]` | Small; if it stays high, the steps are too large |
| `len` | Mean response length in tokens | Stable; a climb to `max_new_tokens` or a collapse to a few tokens are both warnings |
| `eos` | Share of responses that ended with end-of-text | Near the SFT model's rate; falling means stories stop ending |
| `gen tokens/s`, `s/step` | Sampling speed and wall time per step | Speed only; compare runs on the same machine |
| `entropy` | Mean next-token entropy over response tokens (only with `entropy_coef > 0`) | Slowly falling at most; a collapse means the policy has become nearly deterministic |

The JSONL log has a few more: `mean_token_reward`, `approx_kl` (mean old minus new log-prob during the update), `gen_seconds`, `response_len`, `step_seconds`. Read the `tiny` run with the table: step 1 has `kl 0.000` because the policy and the reference are identical before the first update. `kl` dips below zero at step 13: it is a sample estimate (the log-probabilities of the tokens that were actually drawn), so a small batch can come out negative even though the true KL cannot. `policy_loss` is about 0 because whitened advantages average to 0 and the ratio starts at 1. `clipfrac` stays 0 because steps this small never move a ratio by 20%. Nothing in a 20-step run of a 2-layer model is a trend.

### The small run: what reward hacking looks like in a log

The `small` chain was produced by `tutorial/code/rebuild.py --size small` on an Apple M4 Max; its logs are in `runs/tutorial/small/`. One PPO step scores only 8 responses, so the per-step numbers jump around. [`tutorial/code/ppo/log_summary.py`](code/ppo/log_summary.py) averages a log over windows of steps:

```bash
.venv/bin/python tutorial/code/ppo/log_summary.py runs/tutorial/$SIZE/ppo/ppo_log.jsonl --window 20
```

With `SIZE=small` (the existing chain run, 100 steps):

```
    steps     reward         kl        eos        len   clipfrac      tok/s     s/step
     1-20      1.819     -0.580      0.938    167.456      0.000    227.450      6.435
    21-40     -0.564      3.653      0.787    190.431      0.000    202.015      8.037
    41-60      1.152      8.083      0.581    223.969      0.000    244.917      7.855
    61-80      0.908      8.271      0.644    220.312      0.000    237.389      7.942
   81-100      0.856     10.127      0.900    188.144      0.001    226.545      7.151
      max      5.875     15.928      1.000    255.250      0.007    298.372      9.202
```

Read it column by column:

- `kl` climbs steadily: from about 0 to a window mean of 10.1, with 13.3 at the last step and 15.9 at its peak. That is a sum over roughly 190 tokens, so about 0.07 nats per token, but it never levels off. The policy is still walking away from the SFT model when the run ends.
- `reward` (training rollouts, temperature 1.0) shows no clear trend through the noise. The evaluation in Chapter 12 tells a different story: with the same prompts and seed for every model, the PPO model's reward-model score is 1.632 against the SFT model's 0.361.
- `eos` falls from 0.94 to 0.58 in the middle of the run while `len` rises towards the 256-token limit: for a stretch, many stories stopped ending. It recovered in the last 20 steps.
- `value_loss` (not shown; in the JSONL) fell from a window mean of 1.75 to about 0.5–0.7: the value head learned.
- Sampling was 93% of the step time, and a step took about 7.5 s, so the 100 steps took 12.5 minutes.

The verdict comes from Chapter 12's measurements that do not ask the reward model: the share of the prompts' required words that appear in the story fell from 0.053 to 0.027, and word diversity fell too. A reward-model score up more than four-fold while the stories follow the prompt less is the signature of **reward hacking**: the policy has learned what pleases this reward model, not what makes a better story. The `small` preset made it easy: its learning rates are 10x the shipped ones, so 100 steps moved the policy far (the summed KL of 13 says how far). Experiment 3 lowers the learning rate.

### The detach and the two clips, on your own models

[`tutorial/code/ppo/detach_demo.py`](code/ppo/detach_demo.py) builds a `PPOTrainer` on the CPU from your chain's SFT and reward models, samples one rollout of 4 prompts, and multiplies the reward-model scores by a scale before the advantages are computed (to pretend the reward model scored on a larger scale). It then measures the gradient norm each loss sends into the language model:

```bash
.venv/bin/python tutorial/code/ppo/detach_demo.py --size "$SIZE"
```

With `SIZE=small`:

```
[data] 8 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
score scale 1: policy loss -0.0000   value loss 1.1670
LM grad norm from the policy loss            : 1.5271
LM grad norm from 0.5 * value loss, attached : 1.6655
LM grad norm from 0.5 * value loss, detached : 0.0000
value-head grad norm from 0.5 * value loss  : 1.7594

[data] 8 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
score scale 20: policy loss -0.0000   value loss 120.9824
LM grad norm from the policy loss            : 1.6423
LM grad norm from 0.5 * value loss, attached : 16.9324
LM grad norm from 0.5 * value loss, detached : 0.0000
value-head grad norm from 0.5 * value loss  : 11.8358
```

The policy loss sends about 1.5–1.6 into the language model at both scales. Without the detach, the value loss would send 1.67 at scale 1 (already more than the policy) and 16.9 at scale 20, ten times the policy's. With the detach it sends exactly zero. (On `tiny` the same script printed 0.55 for the policy and 0.18 and 4.45 for the attached value loss.)

[`tutorial/code/ppo/grad_clip_demo.py`](code/ppo/grad_clip_demo.py) builds exactly the loss `ppo_update` builds (`pg_loss + vf_coef * v_loss`), runs `backward()`, then clips the same gradients two ways: one shared clip over every parameter (how the code worked before this fix) and `clip_grad_norms`:

```bash
.venv/bin/python tutorial/code/ppo/grad_clip_demo.py --size "$SIZE"
```

With `SIZE=tiny`:

```
[data] 8 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
score scale 1: value loss 0.4323
  norms before clipping   LM 0.5487   value head 0.5874
  LM norm after clipping  shared clip (before the fix) 0.5487   clip_grad_norms 0.5487
[data] 8 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
score scale 20: value loss 64.7268
  norms before clipping   LM 0.5306   value head 15.1529
  LM norm after clipping  shared clip (before the fix) 0.0350   clip_grad_norms 0.5306
```

At scale 1 the combined norm is below `grad_clip` (1.0), so neither scheme clips anything. At scale 20 the value head's gradient (15.2) pushes the combined norm far above 1.0, and a shared clip would cut the language model's gradient from 0.53 to 0.035, a fifteenth, for no reason the policy caused. With separate clips the language model keeps its full 0.53 and only the value head is scaled down. With `SIZE=small` the language model's own norm (1.53 at scale 1) is already above 1.0, so `clip_grad_norms` brings it to exactly 1.0, while the shared clip cut it to 0.66 at scale 1 and to 0.14 at scale 20. The test `test_value_gradient_does_not_shrink_the_lm_update` in [`tests/test_alignment_rl.py`](../tests/test_alignment_rl.py) checks the same thing.

## Experiments

Each experiment changes one value in a copy of the preset's config. [`tutorial/code/ppo/config_variant.py`](code/ppo/config_variant.py) writes that copy to `runs/tutorial/$SIZE/<name>/`, points its log (or results file) into the same folder, refuses a key the preset does not have, and prints the copy's path, so the chain's own files under `runs/tutorial/$SIZE/ppo/` are never overwritten.

### 1. The entropy bonus

Turn the bonus on with a strong coefficient and run 20 steps:

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage ppo \
      --name ppo_entropy --set entropy_coef=0.1)
.venv/bin/python 06_ppo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo_entropy/ppo_policy.pt --max_steps 20 --device "$DEVICE"
```

With `SIZE=tiny` on the CPU, every fifth line:

```
[config_variant] runs/tutorial/tiny/ppo_entropy/ppo_config.json (entropy_coef=0.1)
...
step 1/20 | reward +1.177 | kl 0.000 | policy_loss -0.0007 | value_loss 0.4261 | clipfrac 0.000 | len 60 | eos 0.50 | gen 153 tokens/s | 2.1s/step | entropy 10.256
...
step 5/20 | reward +0.247 | kl -0.041 | policy_loss -0.0003 | value_loss 0.4489 | clipfrac 0.000 | len 36 | eos 0.50 | gen 115 tokens/s | 1.7s/step | entropy 10.257
...
step 10/20 | reward +0.509 | kl -0.086 | policy_loss -0.0002 | value_loss 0.4034 | clipfrac 0.000 | len 48 | eos 0.75 | gen 87 tokens/s | 2.9s/step | entropy 10.240
...
step 15/20 | reward +0.341 | kl -0.124 | policy_loss -0.0003 | value_loss 0.3183 | clipfrac 0.000 | len 38 | eos 0.75 | gen 152 tokens/s | 1.3s/step | entropy 10.236
...
step 20/20 | reward +0.692 | kl -0.291 | policy_loss -0.0002 | value_loss 0.4435 | clipfrac 0.000 | len 52 | eos 0.50 | gen 218 tokens/s | 1.4s/step | entropy 10.240
[saved] runs/tutorial/tiny/ppo_entropy/ppo_policy.pt at step 20
```

Two things to see. The `entropy` column appears, near 10.26 nats: the `tiny` model is barely trained, and `ln(50257) = 10.82` would be a uniform guess over the whole vocabulary (sampling still looks sensible because top-k 50 cuts the long tail). And `kl` turns steadily negative (-0.291 at step 20, against +0.091 without the bonus): the bonus moves probability away from the tokens the policy likes most and onto the tail, so the tokens it actually samples become *less* likely than under the reference, and the per-token `log pi - log pi_ref` comes out negative. With `entropy_coef` 0.01 the same run ended at `kl 0.064` and entropy 10.256: almost no effect.

[`tutorial/code/ppo/policy_entropy.py`](code/ppo/policy_entropy.py) measures the same entropy for any checkpoint on its own samples (the first 16 PPO prompts, one seed for all):

```bash
.venv/bin/python tutorial/code/ppo/policy_entropy.py --size "$SIZE" --device "$DEVICE" \
    --checkpoint runs/tutorial/$SIZE/sft/sft_model.pt \
    --checkpoint runs/tutorial/$SIZE/ppo/ppo_policy.pt \
    --checkpoint runs/tutorial/$SIZE/ppo_entropy/ppo_policy.pt
```

With `SIZE=tiny`:

```
[data] 16 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
checkpoint                                          entropy     len    eos
runs/tutorial/tiny/sft/sft_model.pt                  10.260    38.6   0.62
runs/tutorial/tiny/ppo/ppo_policy.pt                 10.254    38.6   0.62
runs/tutorial/tiny/ppo_entropy/ppo_policy.pt         10.263    38.6   0.62
```

PPO without the bonus lowered the entropy slightly (10.254); with the bonus it rose slightly (10.263). On `small` the SFT model sits at 2.72 nats and the chain's PPO model at 2.73 (Chapter 11 shows the measurement): that run did not collapse, so its failure was not entropy but reward hacking, which the bonus does not address. Use the bonus when `entropy` (or the evaluation's distinct-n, Chapter 12) falls steadily; start around 0.01 and watch `kl`.

### 2. The KV cache in the PPO loop

First measure one rollout's sampling both ways. [`tutorial/code/ppo/kv_rollout.py`](code/ppo/kv_rollout.py) takes the first `batch_size` PPO prompts and samples them from your SFT model exactly as `06_ppo.py` does, from the same seed, without and with the cache:

```bash
.venv/bin/python tutorial/code/ppo/kv_rollout.py --size "$SIZE" --device "$DEVICE"
```

With `SIZE=tiny` on the CPU:

```
[data] 4 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[kv_rollout] 4 prompts, max_new_tokens 64, device cpu
use_kv_cache false:   206 tokens in   0.76 s =     272 tokens/s
use_kv_cache true :   206 tokens in   0.35 s =     595 tokens/s
speed-up 2.2x; 4/4 responses identical with and without the cache
```

With `SIZE=small` on the Apple GPU (`--device mps`, 8 prompts, 256 new tokens):

```
[kv_rollout] 8 prompts, max_new_tokens 256, device mps
use_kv_cache false:  1420 tokens in  10.31 s =     138 tokens/s
use_kv_cache true :  1363 tokens in   4.37 s =     312 tokens/s
speed-up 2.4x; 4/8 responses identical with and without the cache
```

On the CPU the two paths return the same tokens. On the Apple GPU they agreed on 4 of 8 responses: under bf16 autocast the cached and uncached computations add numbers in a different order, a logit moves in the third digit, and once one sampled token differs, the rest of that story differs. Both are correct samples from the same model. The speed-ups (2.2x and 2.4x here; a second `tiny` run on a busier CPU measured 3.0x) grow with the response length, because without the cache every new token re-reads the whole sequence.

Now switch it on in the PPO loop itself, for 5 steps:

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage ppo \
      --name ppo_kv --set use_kv_cache=true)
.venv/bin/python 06_ppo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo_kv/ppo_policy.pt --max_steps 5 --device "$DEVICE"
```

```
[config_variant] runs/tutorial/tiny/ppo_kv/ppo_config.json (use_kv_cache=True)
[runtime] device=cpu dtype=float32 (weights float32)
[data] 200 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to runs/tutorial/tiny/ppo_kv/ppo_log.jsonl
step 1/5 | reward +1.177 | kl 0.000 | policy_loss -0.0007 | value_loss 0.4261 | clipfrac 0.000 | len 60 | eos 0.50 | gen 294 tokens/s | 1.4s/step
step 2/5 | reward -0.048 | kl 0.008 | policy_loss -0.0004 | value_loss 0.4859 | clipfrac 0.000 | len 48 | eos 0.50 | gen 213 tokens/s | 1.6s/step
step 3/5 | reward +0.881 | kl 0.004 | policy_loss -0.0004 | value_loss 0.3836 | clipfrac 0.000 | len 44 | eos 0.75 | gen 177 tokens/s | 1.6s/step
step 4/5 | reward +0.960 | kl 0.009 | policy_loss -0.0003 | value_loss 0.4356 | clipfrac 0.000 | len 44 | eos 0.50 | gen 106 tokens/s | 2.3s/step
step 5/5 | reward +0.247 | kl 0.015 | policy_loss -0.0003 | value_loss 0.4487 | clipfrac 0.000 | len 36 | eos 0.50 | gen 75 tokens/s | 2.6s/step
[saved] runs/tutorial/tiny/ppo_kv/ppo_policy.pt at step 5
```

On the CPU, rewards, KL, losses and lengths are identical to the first five steps of the chain run above: the cache changes how fast tokens are drawn, not which. (The `gen tokens/s` column is not comparable here: the machine was busy with other work while these ran.) The cache speeds up sampling only; the update still runs the full sequence with gradients, as it must.

### 3. A lower learning rate, against the hacking

The `small` run hacked its reward model with learning rates of 2e-5 (policy) and 1e-3 (value head), 10x the shipped values. Run PPO again at the shipped values, 2e-6 and 1e-4:

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage ppo \
      --name ppo_lowlr --set learning_rate=2e-6 --set value_lr=1e-4)
.venv/bin/python 06_ppo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo_lowlr/ppo_policy.pt --device "$DEVICE"
.venv/bin/python tutorial/code/ppo/log_summary.py runs/tutorial/$SIZE/ppo/ppo_log.jsonl --window 5
.venv/bin/python tutorial/code/ppo/log_summary.py runs/tutorial/$SIZE/ppo_lowlr/ppo_log.jsonl --window 5
```

With `SIZE=tiny`, the end of the training run, then the summary of the chain run, then the summary of the lower learning rate:

```
[config_variant] runs/tutorial/tiny/ppo_lowlr/ppo_config.json (learning_rate=2e-06, value_lr=0.0001)
...
step 20/20 | reward +0.684 | kl 0.013 | policy_loss -0.0000 | value_loss 0.6451 | clipfrac 0.000 | len 52 | eos 0.50 | gen 255 tokens/s | 1.0s/step
[saved] runs/tutorial/tiny/ppo_lowlr/ppo_policy.pt at step 20
    steps     reward         kl        eos        len   clipfrac      tok/s     s/step
      1-5      0.643      0.007      0.550     46.050      0.000     78.361      3.349
     6-10      0.739      0.035      0.550     45.200      0.000     84.134      2.618
    11-15      0.640      0.038      0.600     42.700      0.000    102.754      2.258
    16-20      0.451      0.084      0.550     47.450      0.000    136.213      1.741
      max      1.177      0.098      1.000     64.000      0.000    189.546      5.749
    steps     reward         kl        eos        len   clipfrac      tok/s     s/step
      1-5      0.638      0.001      0.550     46.050      0.000    207.771      1.085
     6-10      0.441      0.004      0.500     46.200      0.000    233.639      0.954
    11-15      0.572      0.005      0.550     43.000      0.000    151.032      1.450
    16-20      0.450      0.009      0.550     47.450      0.000    216.930      1.113
      max      1.177      0.013      1.000     64.000      0.000    335.106      2.120
```

The KL grows about ten times more slowly (0.009 against 0.084 in the last window): the policy stays much closer to the SFT model. (The speed columns differ only because the machine was less busy during the second run.) Then evaluate the new policy next to the SFT model with Chapter 12's evaluation; a copy of the eval config writes its results into the same experiment folder, and `--grpo none` names a file that does not exist, so the evaluator skips that row:

```bash
ECFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage eval --name ppo_lowlr)
.venv/bin/python 08_evaluate.py --config "$ECFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo runs/tutorial/$SIZE/ppo_lowlr/ppo_policy.pt \
    --grpo none --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device "$DEVICE"
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/ppo_lowlr/eval_config.json (no changes)
[runtime] device=cpu dtype=float32 (weights float32)
[data] 16 held-out prompts from data/instruct/TinyStories-Instruct-valid.txt
[done] sft: rm_score 0.550, word_coverage 0.000, eos_rate 0.562, mean_length 49.375, distinct_1 0.408, distinct_2 0.932
[done] ppo: rm_score 0.550, word_coverage 0.000, eos_rate 0.562, mean_length 49.375, distinct_1 0.408, distinct_2 0.932
[skip] grpo: no checkpoint at none

model        rm_score  word_coverage       eos_rate    mean_length     distinct_1     distinct_2
sft             0.550          0.000          0.562         49.375          0.408          0.932
ppo             0.550          0.000          0.562         49.375          0.408          0.932
...
```

On `tiny`, 20 steps at the low rate left the evaluation unchanged: the policy moved too little to change a single one of 16 seeded stories, a reminder that a lower learning rate also means slower learning. The interesting run is `small`. Run the two blocks above with `SIZE=small`: the PPO run takes about as long as the chain's (about 13 minutes on an M4 Max), the evaluation a few minutes. Then compare its table with the chain's PPO row in `runs/tutorial/small/eval/eval_results.json` (rm_score 1.632, word_coverage 0.027, eos_rate 0.92). The question to answer is whether the lower rate keeps `word_coverage` at the SFT model's 0.053 while still raising `rm_score`. This chapter does not quote that result because it was not run here; your own run answers it. If the reward barely moves, try 5e-6 in between, or keep the rate and raise `kl_coef`.

### 4. A larger score scale

Repeat the detach measurement at more scales and watch which line grows:

```bash
.venv/bin/python tutorial/code/ppo/detach_demo.py --size "$SIZE" --scale 1 --scale 5 --scale 20
```

With `SIZE=tiny`, the three gradient-norm lines of each scale:

```
...
score scale 1: policy loss -0.0000   value loss 0.4323
LM grad norm from the policy loss            : 0.5487
LM grad norm from 0.5 * value loss, attached : 0.1806
LM grad norm from 0.5 * value loss, detached : 0.0000
...
score scale 5: policy loss -0.0000   value loss 3.9685
LM grad norm from the policy loss            : 0.5317
LM grad norm from 0.5 * value loss, attached : 1.0380
LM grad norm from 0.5 * value loss, detached : 0.0000
...
score scale 20: policy loss +0.0000   value loss 64.7268
LM grad norm from the policy loss            : 0.5306
LM grad norm from 0.5 * value loss, attached : 4.4524
LM grad norm from 0.5 * value loss, detached : 0.0000
...
```

Only the "attached" line grows with the scale (0.18, 1.04, 4.45, roughly in proportion to it); the policy's line stays at 0.53–0.55 and the detached line at zero. That is the whole argument for the detach in one experiment.

## Exercises

1. In the GAE example, what would token 1's advantage be with `lam = 1.0` instead of 0.95?

<details><summary>Answer</summary>

With `lam = 1.0` (and `gamma = 1.0`) the advantages simply add up the deltas from the end. Token 3: 0.5. Token 2: 0.525 + 0.5 = 1.025. Token 1: 0.49 + 1.025 = 1.515. Equivalently, the return from token 1 is -0.01 + 0.025 + 2.0 = 2.015, minus its value 0.5 = 1.515.
</details>

2. Why is `policy_loss` near zero on every step, even when the reward is rising?

<details><summary>Answer</summary>

On the first epoch the ratio is exactly 1, so the loss is minus the mean of the whitened advantages, and whitening makes that mean 0. The second epoch pulls it slightly below 0, but never by much (the `small` run's window means were between -0.0016 and -0.0033). The value tells you nothing about how good the stories are; its gradient is what changes the policy. Watch `reward`, `kl`, `len`, `eos` and the evaluation instead.
</details>

3. A token has advantage -1 and its ratio after one update is 0.7. Does it still receive a gradient from the policy loss?

<details><summary>Answer</summary>

No. Unclipped is `-(-1) * 0.7 = 0.7`, clipped is `-(-1) * 0.8 = 0.8`. The maximum is the clipped term, a constant, so its gradient is zero: the token's probability has already fallen as far as PPO allows in one rollout.
</details>

4. The `small` run's `kl` ended at 13.3. Is that per token? Roughly how far is the policy from the SFT model per token?

<details><summary>Answer</summary>

No: `kl` is the sum over a response's tokens of `log pi - log pi_ref`, averaged over the 8 responses. The last 20 steps had a mean length of about 188 tokens, so 13.3 is roughly 0.07 nats per token. Small per token, but it adds up over a story, and the KL penalty in the reward (`kl_coef` 0.05 times that sum, about 0.67) had become a sizeable fraction of the reward-model score it was meant to restrain.
</details>

5. With `entropy_coef` 0.1 on `tiny`, the `kl` column went negative and kept falling. Is the policy getting closer to the reference?

<details><summary>Answer</summary>

No. The logged `kl` is the k1 estimate on the policy's own samples: `log pi(token) - log pi_ref(token)` for the tokens that were drawn. The bonus spreads probability onto many tokens, so each drawn token gets a little less probability under the policy than under the reference, and the estimate turns negative. The true KL is never negative and has grown. Chapter 11 introduces the k3 estimator, which cannot go negative.
</details>

6. The value head is detached. Why does `ppo_update` still call `clip_grad_norms` instead of a single `clip_grad_norm_(policy.parameters(), grad_clip)`?

<details><summary>Answer</summary>

A single clip computes one norm over the language model and the value head together and, when that norm is above `grad_clip`, scales every gradient by the same factor. The detach keeps the value loss from changing the direction of the language model's gradient, but through the shared norm it could still change its size. In the `tiny` scale-20 run the value head's norm was 15.2 against 0.53 for the language model, and a shared clip at 1.0 would have cut the language model's gradient to 0.035.
</details>

## Troubleshooting

- **`no prompt fits: context_length ... - max_new_tokens ...`**: your preset's model context is too short for `max_new_tokens`. Lower `max_new_tokens` in your preset's `ppo_config.json` or raise `context_length` (and pre-train again).
- **`[tutorial] runs/tutorial/<size>/sft/sft_model.pt does not exist yet`** (from a script) or a missing-checkpoint message from `06_ppo.py`: run the "Before you start" block.
- **`ValueError: entropy_coef must be >= 0`** or **`use_kv_cache must be true or false`**: a config value has the wrong type; `config_variant.py` reads `--set use_kv_cache=true` as JSON, so write `true`, not `True`.
- **`kl` keeps climbing and `eos` falls**: the policy is chasing the reward model. Lower `learning_rate`, raise `kl_coef`, or stop earlier and evaluate a checkpoint saved at a lower step (copy `ppo_policy.pt` aside when it is saved; the next save overwrites it).
- **`value_loss` does not fall**: the value head is not learning; check `value_lr`.
- **`clipfrac` stays above about 0.2**: the steps are too big for the rollout; lower `learning_rate` or `ppo_epochs`.
- **Runs differ from the outputs here on an Apple GPU or CUDA**: expected; only CPU runs repeat bit for bit.
- **Slow steps**: sampling is over 90% of a step. Set `"use_kv_cache": true` in your preset's PPO config (Experiment 2), or lower `max_new_tokens`.
- **The run stopped half-way**: PPO has no resume. Run the same command again; it starts from the SFT model and overwrites `ppo_policy.pt`. `tutorial/code/rebuild.py` does the same: it reads the `step` stored in `ppo_policy.pt` (saved every `save_every` steps) and reruns the stage unless that step is the config's `max_steps`.

## On your hardware

**Mac (Apple GPU).** Measured on an Apple M4 Max: the `small` PPO stage took 12.5 minutes of steps (about 7.5 s per step of 8 prompts and up to 256 new tokens, 93% of it sampling); the KV cache made one such rollout's sampling 2.4x faster. For the full 270M model with random weights, the repository's README reports about 30 s per step on `mps` at the shipped 8 prompts and 256 tokens, so the 500 steps of `full` take about 4 hours without the cache. The default `--device auto` picks `mps`.

**Linux, NVIDIA DGX GB10 and RTX 4090.** `--device auto` picks CUDA with bf16 autocast and float32 weights. Run the chain's PPO stage with `SIZE=full` inside `tmux` (Chapter 12 shows how and lists every stage):

<!-- skip-check: full 270M PPO, 500 steps, hours on a large GPU -->
```bash
SIZE=full
.venv/bin/python 06_ppo.py --config config/sizes/$SIZE/ppo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo/ppo_policy.pt --device cuda
```

No NVIDIA timings are quoted here because none were measured; read your own from the `s/step` column. Memory, from the arithmetic in Chapter 12 (`tutorial/code/evaluation/memory_budget.py --size full`): the trained policy needs 2.63 GB (16 bytes per parameter for weights, gradients and AdamW), the frozen reference and reward model 1.32 GB, and one forward pass's logits 1.50 GB (8 rows x 373 tokens x 50,257), about 5.5 GB before the activations of the backward pass, which the arithmetic does not cover. That leaves most of an RTX 4090's 24 GB for activations, and the GB10's GPU shares the machine's large unified memory; confirm with `nvidia-smi` during the first steps rather than trusting the arithmetic. The `full` preset logs to W&B when you are logged in (`"logger": "auto"`), otherwise to `runs/tutorial/full/ppo/ppo_log.jsonl`.

## Recap

- One PPO step: pick prompts, sample to end-of-text (optionally with the KV cache), score with the reward model, record old, reference and value estimates, shape rewards with the KL penalty, run GAE, take `ppo_epochs` clipped steps.
- Log-probabilities are always computed in float32; bf16 rounds a ratio of 1.003 to 1.0.
- GAE gives each token its own credit; whitening makes advantages relative and scale-free; clipping stops pushing a token once its ratio leaves `[0.8, 1.2]`.
- The value head reads detached hidden states and is clipped separately, so the value loss, which grows with the reward scale, can neither rewrite nor shrink the language model's update.
- The entropy bonus (`entropy_coef`) keeps the policy spread out; it is off by default and it does not stop reward hacking.
- `use_kv_cache` made rollout sampling 2.2–2.4x faster here, with identical tokens on the CPU.
- The `small` run's summed KL reached 13 while its reward-model score rose and its word coverage fell: reward hacking, helped by 10x learning rates; watch `kl`, `len` and `eos`, and confirm with the evaluation.

Next: [Chapter 11 — RLHF with GRPO](11-grpo.md).
