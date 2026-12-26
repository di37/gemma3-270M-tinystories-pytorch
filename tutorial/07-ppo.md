# Chapter 7 — RLHF with PPO

> You will follow one PPO step from prompt to gradient, check each piece with real numbers, and learn to read the training log well enough to tell a healthy run from a broken one.

**Time:** ~45 min reading, ~5 min running (plus about 4 h for a full run on this Mac, less on the DGX).  **Prerequisite:** [Chapter 6 — The reward model](06-reward-model.md).

## Why this matters

After Chapter 5 your model follows the prompt template, and after Chapter 6 you have a reward model that gives any (prompt, story) pair a score. Supervised fine-tuning can only copy stories that already exist. Reinforcement learning from human feedback (RLHF) lets the model write its own stories and then nudges it towards the ones the reward model scores higher.

PPO (Proximal Policy Optimization) is the classic algorithm for this step, the one used to train InstructGPT. It has more moving parts than anything else in this repository: three models, a value head, a KL penalty, GAE, clipping. Each part exists to stop one specific failure. If you know which failure each part prevents, you can read a PPO log and know what went wrong.

## The idea

A few words first. The **policy** is the model you are training; it starts as a copy of the SFT model. An **action** is one generated token. A **rollout** is a batch of prompts plus the responses the policy sampled for them, together with everything recorded about them at sampling time.

[`06_ppo.py`](../06_ppo.py) only parses the command line and calls `PPOTrainer.from_args(args).fit()`. The work happens in `PPOTrainer.train_step` in [`alignment/trainers/ppo.py`](../alignment/trainers/ppo.py), which does this once per step:

1. **Pick prompts.** Take the next `batch_size` prompts from the pool.
2. **Sample.** The policy writes a response to each prompt, stopping at `<|endoftext|>` or after `max_new_tokens`.
3. **Score.** The frozen reward model gives each full response one number.
4. **Record.** Store the policy's log-probabilities of the sampled tokens (the "old" log-probs), the frozen reference model's log-probs of the same tokens, and the value head's estimates.
5. **Shape the reward.** Every response token gets a small penalty for drifting from the reference model; the last token also gets the reward-model score.
6. **Estimate advantages.** GAE turns those per-token rewards and the value estimates into an advantage for each token: how much better this token turned out than the value head expected.
7. **Update.** Take `ppo_epochs` gradient steps on the clipped PPO loss, reusing the same rollout.

There are three models in memory. The **policy** (trained), the **reference** (a frozen copy of the SFT model, used only for the KL penalty) and the **reward model** (frozen). The value head is a single `Linear(emb_dim, 1)` on top of the policy.

### Why a KL penalty

The reward model was trained on human-written stories and their damaged versions (Chapter 6). It has never seen what a policy produces after hundreds of RL updates. Left alone, the policy will find text that scores high but is not a good story. The KL penalty charges the policy for every token where its log-probability differs from the reference model's, so a high score has to be earned close to what the SFT model would write. The **KL divergence** is a measure of how different two probability distributions are; it is zero when they agree.

### Why advantages and a value head

The reward arrives only at the end of the response. If you gave every token the same final score, a good token in a bad story would be punished. The value head learns to predict, at every position, the reward still to come. The advantage of a token is then "what actually happened" minus "what the value head expected", which gives each token its own credit.

### Why clipping

The update reuses a rollout that was sampled by the policy as it was before the update. After one gradient step the policy is already different, so the old samples are slightly stale. PPO measures the change per token with the ratio `new probability / old probability` and stops pushing once that ratio leaves the band `[1 - clip_eps, 1 + clip_eps]`. That keeps each step small enough that the old samples are still a fair guide.

## Code tour

### Prompts: every prompt gets a turn

Code excerpts in this chapter leave out the Google-style docstrings; `...` marks where one was. The PPO pieces live in four small modules: [`alignment/rl/rollout.py`](../alignment/rl/rollout.py) (prompts, packing, log-probs, scores), [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) (generation), [`alignment/rl/ppo.py`](../alignment/rl/ppo.py) (the PPO maths) and [`alignment/rl/masked.py`](../alignment/rl/masked.py) (averages over response tokens). `PPOTrainer` in [`alignment/trainers/ppo.py`](../alignment/trainers/ppo.py) ties them together, and its base class `BaseTrainer` ([`alignment/trainers/base.py`](../alignment/trainers/base.py)) runs the step loop, the logging and the periodic saves that every stage shares.

[`alignment/rl/setup.py`](../alignment/rl/setup.py) `load_prompts` reads `num_prompts` records from the Instruct train file, after skipping the first `prompt_skip` (40,000) records that SFT and the reward model used. It drops prompts too long to leave room for `max_new_tokens`. [`alignment/rl/rollout.py`](../alignment/rl/rollout.py) `select_prompts` then walks through the pool in order:

```python
def select_prompts(prompts: list[T], step: int, batch_size: int) -> list[T]:
    ...
    start = (step * batch_size) % len(prompts)
    return [prompts[(start + i) % len(prompts)] for i in range(batch_size)]
```

`PPOTrainer.train_step` calls it with `step - 1`, so the first step gets prompts 0–7, the second 8–15, and so on, wrapping at the end. With the shipped 5,000 prompts and 8 per step, a 500-step run sees 4,000 different prompts and never repeats one. The test `test_select_prompts_cycles_through_the_whole_pool_with_wrap_around` checks the wrap-around.

### Sampling: batched, to end-of-text, no KV cache

[`alignment/rl/sampling.py`](../alignment/rl/sampling.py) `generate` samples with temperature and top-k. The baseline `Gemma3Model` has no **KV cache** (a store of each layer's keys and values for tokens already processed), so every new token re-runs the model over the whole sequence so far. That is why sampling dominates step time.

Prompts have different lengths, so the batch is right-padded and each row reads the logits at its own last real position. Causal attention means a row never looks at the padding to its right, so batching does not change what a row sees. A row is finished once it samples `<|endoftext|>` (id 50256); the loop stops when every row is finished or after `max_new_tokens`. A response that hits the limit has no end-of-text token; the log's `eos` column counts how many did end.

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

Here is why that `.float()` matters. This snippet:

```python
print(torch.tensor(1.003).to(torch.bfloat16).item())      # a PPO ratio stored in bf16
print(torch.tensor(1.003).item())                         # the same ratio in float32
torch.manual_seed(0)
logits = torch.randn(1, 50257) * 3
lp32 = F.log_softmax(logits, dim=-1)
lp16 = F.log_softmax(logits.bfloat16(), dim=-1).float()
print("largest log-prob error in bf16:", (lp32 - lp16).abs().max().item())
```

prints:

```
1.0
1.003000020980835
largest log-prob error in bf16: 0.07118034362792969
```

bfloat16 has about 3 significant digits; next to 1.0 the gap between representable numbers is 0.0078. A ratio of 1.003, a typical size for one PPO update, rounds to exactly 1.0, so the update would look like it changed nothing. And a log-softmax over 50,257 entries in bf16 is off by up to 0.07, which is a ratio error of about 7%: larger than the change PPO is trying to measure. So the matrix multiplications run in bf16 for speed, and the log-softmax runs in float32 for accuracy.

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

`self.models` is an `RLModels` ([`alignment/rl/setup.py`](../alignment/rl/setup.py)): the policy, the frozen reference and the frozen reward model, loaded together by `RLModels.load`. `self.runtime.autocast()` ([`core/runtime.py`](../core/runtime.py)) is bf16 autocast on a GPU and a no-op on the CPU.

The reward model reads each sequence's last real token (`attention_mask` tells it where that is) and returns one float32 score per row.

### KL-shaped rewards

[`alignment/rl/ppo.py`](../alignment/rl/ppo.py) `kl_shaped_rewards`:

```python
rewards = -kl_coef * (logprobs - ref_logprobs) * action_mask
rows = torch.arange(rewards.size(0), device=rewards.device)
bonus = torch.zeros_like(rewards)
bonus[rows, last_action_index(action_mask)] = scores.to(rewards.dtype)
return rewards + bonus
```

In words: a token the policy now likes more than the reference did (`logprobs > ref_logprobs`) costs `kl_coef` times the difference; a token it likes less earns a little. The reward-model score is added on the last response token only. `kl_coef` is 0.05 in [`config/ppo_config.json`](../config/ppo_config.json).

### GAE, by hand

**GAE** (Generalised Advantage Estimation) computes each token's advantage from right to left:

```
delta_t = r_t + gamma * V_{t+1} - V_t
A_t     = delta_t + gamma * lam * A_{t+1}
```

`delta_t` is the one-step surprise: the reward you got plus the value of where you landed, minus the value you expected. `A_t` adds up the surprises from here to the end, each further one shrunk by `gamma * lam`. After the last response token there is no next state, so `V_{t+1}` and `A_{t+1}` are 0. With `gamma` 1.0 and `lam` 0.95 (the shipped values) the reward is not discounted, but later surprises count a little less, which lowers the variance.

Take one sequence with one prompt position and three response tokens, and run the repository's own functions:

```python
from alignment.rl.masked import masked_whiten
from alignment.rl.ppo import gae, kl_shaped_rewards

mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
logp = torch.tensor([[0.0, -1.0, -2.0, -0.5]])       # policy log-probs of the sampled tokens
ref  = torch.tensor([[0.0, -1.2, -1.5, -0.5]])       # frozen SFT model's log-probs of the same tokens
rewards = kl_shaped_rewards(torch.tensor([2.0]), logp, ref, mask, kl_coef=0.05)
values = torch.tensor([[0.0, 0.5, 1.0, 1.5]])        # value head's guesses
adv, ret = gae(rewards, values, mask, gamma=1.0, lam=0.95)
print(masked_whiten(adv, mask))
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

The test `test_gae_does_not_bootstrap_from_padding` checks that values at prompt and padding positions never leak in.

### Whitening

`prepare_advantages` passes the advantages through `masked_whiten` ([`alignment/rl/masked.py`](../alignment/rl/masked.py)), which shifts and scales them to mean 0 and standard deviation 1 over all response tokens in the batch. Two consequences. The size of the policy update no longer depends on the reward model's scale. And signs become relative: in the example the last token's advantage was +0.5, but it was the smallest of the three, so after whitening it is -1.25. In a real batch of 8 responses this means "better than the other tokens in this batch" is pushed up and "worse" is pushed down.

### The clipped losses

`ppo_policy_loss` (per token, then averaged over the mask):

```python
ratio = torch.exp(logprobs - old_logprobs)
unclipped = -advantages * ratio
clipped = -advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
loss = masked_mean(torch.maximum(unclipped, clipped), mask)
```

Taking the maximum of two negated terms is the same as taking the minimum of the two objectives: the pessimistic one. Four tokens with `clip_eps` 0.2:

```
ratio 1.1  A +1  ->  loss -1.10  clipped 0
ratio 1.5  A +1  ->  loss -1.20  clipped 1
ratio 0.9  A -1  ->  loss +0.90  clipped 0
ratio 0.5  A -1  ->  loss +0.80  clipped 1
all four: loss -0.150  clipfrac 0.50
```

Read each row. A good token (`A = +1`) whose probability went up 10% is still rewarded in full (-1.10). Once it has gone up 50%, the loss is capped at -1.20: the clipped term is a constant, so its gradient is zero and PPO stops pushing that token further. The same holds in the other direction for a bad token whose probability already fell to half. `clipfrac` is the share of tokens whose ratio left the band.

`ppo_value_loss` clips the value head the same way, around the values recorded in the rollout (`value_clip` 0.2):

```python
clipped = old_values + torch.clamp(values - old_values, -clip, clip)
return 0.5 * masked_mean(torch.maximum((values - returns) ** 2, (clipped - returns) ** 2), mask)
```

With an old value of 0.0, a new value of 2.0 and a return of 1.0, the unclipped error is `(2 - 1)^2 = 1`, the clipped value is 0.2 and its error is `(0.2 - 1)^2 = 0.64`; the larger one is kept, so the loss is `0.5 * 1 = 0.5`, which is what `ppo_value_loss` returns for those numbers.

### ppo_epochs: reusing one rollout

`ppo_update` in [`alignment/rl/ppo.py`](../alignment/rl/ppo.py) runs `ppo_epochs` (2) full gradient steps on the same rollout. On the first pass the policy is exactly the one that sampled, so every ratio is 1.0 and nothing is clipped. On the second pass the ratios have moved and clipping can start to act. More epochs squeeze more learning out of each expensive rollout, at the cost of staler samples.

```python
loss = pg_loss + cfg["vf_coef"] * v_loss
optimizer.zero_grad(set_to_none=True)
loss.backward()
clip_grad_norms(policy, cfg["grad_clip"])
optimizer.step()
```

`clip_grad_norms` clips the language model and the value head separately; the section after next explains why.

### The value head reads detached hidden states

This is the most important design choice in PPO. `PolicyWithValue.forward` in [`alignment/models/policy.py`](../alignment/models/policy.py):

```python
hidden = self.lm.hidden_states(input_ids)
values = float32_head(self.value_head, hidden.detach())   # detach: critic never trains the LM
return self.lm.logits(hidden), values
```

`Gemma3Model.hidden_states` runs the transformer up to the final RMSNorm and `Gemma3Model.logits` applies the output layer, so `forward` is exactly `logits(hidden_states(x))`. The value head is a `Linear(emb_dim, 1)` built by `scalar_head` in [`alignment/models/heads.py`](../alignment/models/heads.py), the same helper the reward model uses for its score head, and `float32_head` runs it in float32 even under autocast.

One transformer pass produces both the logits and the values, but the value head sees `hidden.detach()`, so the value loss can train only the head. In another small RLHF codebase built the same way but without this detach, PPO turned the model's stories into gibberish. Here is the mechanism. The policy loss uses whitened advantages, so its gradient has the same size whatever the reward scale. The value loss is a squared error in reward units, so its gradient grows with the reward scale. When both flow into the transformer, the value loss can dominate, and the shared weights are rebuilt to predict returns instead of to predict the next word.

You can see this on the tiny stand-in model by multiplying the reward-model scores before computing advantages and measuring the gradient norm that reaches the language model (tiny untrained stand-in model, to show the mechanism; the absolute numbers mean nothing):

```
score scale 1: policy loss +0.0000   value loss 0.5902
LM grad norm from the policy loss            : 0.5493
LM grad norm from 0.5 * value loss, attached : 0.3295
LM grad norm from 0.5 * value loss, detached : 0.0000

score scale 20: policy loss +0.0000   value loss 44.6874
LM grad norm from the policy loss            : 0.5485
LM grad norm from 0.5 * value loss, attached : 3.5067
LM grad norm from 0.5 * value loss, detached : 0.0000
```

The policy loss's gradient stays at 0.55 at every scale. Without the detach, the value loss's gradient on the language model grows from 0.33 to 3.5, more than six times the policy's. With the detach it is exactly zero. The script that printed this is at `/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo/snippets/detach_demo.py`. It builds a `PPOTrainer` on the stand-in files with a helper in the same folder (`rollout_setup.py`), so run it from the repository root as `PYTHONPATH=.:/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo/snippets .venv/bin/python /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo/snippets/detach_demo.py <run folder> <scale>`.

The price of the detach: the value head is only a linear probe on features learned for next-word prediction, so its estimates are rougher. That is why it gets its own learning rate.

### Two gradient clips

The detach keeps the value loss out of the language model's gradient, but one more path connects them: gradient clipping. `clip_grad_norm_` computes a single norm over every parameter it is given and, if that norm is above `grad_clip`, scales all of those gradients down by the same factor. With one clip over `policy.parameters()`, a large value-head gradient raises the shared norm and shrinks the language model's step, even though it never changes the step's direction. So [`alignment/rl/ppo.py`](../alignment/rl/ppo.py) clips the two parts separately:

```python
def clip_grad_norms(policy: PolicyWithValue, max_norm: float) -> tuple[float, float]:
    ...
    lm_norm = torch.nn.utils.clip_grad_norm_(policy.lm.parameters(), max_norm)
    value_norm = torch.nn.utils.clip_grad_norm_(policy.value_head.parameters(), max_norm)
    return float(lm_norm), float(value_norm)
```

It returns both norms as they were before clipping. A second script builds exactly the loss `ppo_update` builds (`pg_loss + vf_coef * v_loss`) on a stand-in rollout, runs `backward()`, then clips the same gradients two ways: once with a single shared clip (how the code worked before this fix) and once with `clip_grad_norms` (tiny untrained stand-in model; the absolute numbers mean nothing):

```
score scale 1: value loss 0.5902
  norms before clipping   LM 0.5493   value head 0.5788
  LM norm after clipping  shared clip (before the fix) 0.5493   clip_grad_norms 0.5493
score scale 20: value loss 44.6874
  norms before clipping   LM 0.5485   value head 3.3305
  LM norm after clipping  shared clip (before the fix) 0.1625   clip_grad_norms 0.5485
```

At scale 1 the combined norm is below 1.0, so neither scheme clips anything. At scale 20 the value head's gradient (3.33) pushes the combined norm to about 3.4, and a shared clip would cut the language model's gradient from 0.55 to 0.16, about a third, for no reason the policy caused. With separate clips the language model keeps its full 0.55 and only the value head is scaled down. The test `test_value_gradient_does_not_shrink_the_lm_update` in [`tests/test_alignment_rl.py`](../tests/test_alignment_rl.py) checks this with a value loss 10,000 times larger than the policy loss. The script is `/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo/snippets/clip_demo2.py`; run it like `detach_demo.py`.

### Two learning rates

`PPOTrainer.setup_optimization` gives the optimizer two parameter groups:

```python
self.optimizer = self.adamw([{"params": self.policy.lm.parameters(), "lr": self.cfg["learning_rate"]},
                             {"params": self.policy.value_head.parameters(), "lr": self.cfg["value_lr"]}])
```

`BaseTrainer.adamw` builds the AdamW optimizer every stage uses; for PPO it has betas (0.9, 0.95) and no weight decay.

The language model moves at 2e-6: it is already good, and RL steps must be tiny. The value head starts from random weights and has to catch up quickly, so it gets 1e-4, fifty times more.

## Run it

The full model is not trained yet, so this run uses **a tiny untrained stand-in model (2 layers, 64-dim embeddings), to show the pipeline runs; its numbers mean nothing**. Its context is 256 tokens, so the shipped `max_new_tokens` of 256 leaves no room for a prompt (`load_prompts` would stop with `no prompt fits`). These commands make copies of the configs with shorter responses, a local log and output paths outside the repository:

```bash
cd /Users/ishamrashik/Desktop/gemma3-ppo-rlhf
S=/private/tmp/claude-501/s/223957603998/scratchpad/g3_smoke
R=/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo
mkdir -p $R/config
.venv/bin/python - <<EOF
import json
R="$R"
def mk(src, dst, **kw):
    c=json.load(open(src)); c.update(kw); json.dump(c, open(dst,"w"), indent=2)
mk("config/sft_config.json", R+"/config/sft_config.json", max_len=256, logger="local", log_path=R+"/sft_log.jsonl")
mk("config/reward_config.json", R+"/config/reward_config.json", max_len=256, logger="local", log_path=R+"/reward_log.jsonl")
mk("config/ppo_config.json", R+"/config/ppo_config.json", max_new_tokens=64, logger="local", log_path=R+"/ppo_log.jsonl")
EOF
```

PPO needs an SFT model and a reward model. These commands make stand-in versions with 20 steps each (Chapters 5 and 6 explain these scripts):

```bash
.venv/bin/python 04_sft.py --config $R/config/sft_config.json --model_config $S/config/model_config.json \
    --init $S/data/models/best_model_params.pt --out $R/sft_model.pt --max_steps 20 --limit 2000 --device mps
.venv/bin/python 05_reward_model.py --config $R/config/reward_config.json --model_config $S/config/model_config.json \
    --sft $R/sft_model.pt --out $R/reward_model.pt --max_steps 20 --limit 400 --device mps
```

```
[saved] .../g3_tutorial_runs/07-ppo/sft_model.pt (eval loss 10.8117, was 10.8265 before SFT)
...
[saved] .../g3_tutorial_runs/07-ppo/reward_model.pt (held-out accuracy 0.521, was 0.512)
```

Now five PPO steps on 50 prompts:

```bash
.venv/bin/python 06_ppo.py --config $R/config/ppo_config.json --model_config $S/config/model_config.json \
    --sft $R/sft_model.pt --reward_model $R/reward_model.pt --out $R/ppo_policy.pt \
    --max_steps 5 --limit 50 --device mps
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] 50 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to .../g3_tutorial_runs/07-ppo/ppo_log.jsonl
step 1/5 | reward +0.404 | kl 0.000 | policy_loss -0.0002 | value_loss 0.6653 | clipfrac 0.000 | len 64 | eos 0.00 | gen 542 tokens/s | 1.1s/step
step 2/5 | reward -0.412 | kl -0.009 | policy_loss -0.0001 | value_loss 0.5956 | clipfrac 0.000 | len 64 | eos 0.00 | gen 727 tokens/s | 0.8s/step
step 3/5 | reward +0.635 | kl 0.001 | policy_loss +0.0000 | value_loss 0.6980 | clipfrac 0.000 | len 64 | eos 0.00 | gen 792 tokens/s | 0.7s/step
step 4/5 | reward +1.052 | kl 0.010 | policy_loss +0.0000 | value_loss 0.7898 | clipfrac 0.000 | len 64 | eos 0.00 | gen 744 tokens/s | 0.8s/step
step 5/5 | reward -0.455 | kl -0.002 | policy_loss -0.0001 | value_loss 0.7052 | clipfrac 0.000 | len 64 | eos 0.00 | gen 532 tokens/s | 1.1s/step
[saved] .../g3_tutorial_runs/07-ppo/ppo_policy.pt at step 5
```

The whole command took about 10 seconds. Chapter 9 evaluates the `ppo_policy.pt` it saved. If you repeat the SFT and reward-model commands on the Apple GPU, expect slightly different numbers from step 1 on: training on `mps` is not bit-for-bit repeatable, and in sampling a tiny weight difference can change which token is drawn. Given the same input files, the PPO run itself repeated exactly.

### Reading the columns

| Column | What it is | Healthy full run |
|---|---|---|
| `reward` | Mean reward-model score of this batch's responses (without the KL penalty) | Noisy, but trending up over tens of steps |
| `kl` | Per-response sum of `log pi - log pi_ref` over the response tokens, averaged over the batch | Starts at 0, grows slowly; a sudden jump means the policy is running away from the SFT model |
| `policy_loss` | The clipped surrogate | Close to 0 always; it is not a progress measure (see below) |
| `value_loss` | The clipped value loss | Should fall early as the value head learns, then stay low |
| `clipfrac` | Share of response tokens whose ratio left `[0.8, 1.2]` | Small; if it stays high, the steps are too large |
| `len` | Mean response length in tokens | Stable; a steady climb to `max_new_tokens` or a collapse to a few tokens are both warning signs |
| `eos` | Share of responses that ended with end-of-text (id 50256) | Near the SFT model's rate; falling means stories stop ending |
| `gen tokens/s` | Sampled tokens per second of sampling time | Speed only; compare runs on the same machine |
| `s/step` | Wall time per step | Speed only |

The JSONL log has a few more: `mean_token_reward`, `approx_kl` (mean old minus new log-prob during the update), `gen_seconds`, `response_len`, `step_seconds`.

Now read the stand-in's log with that table. Step 1 has `kl 0.000` because the policy and the reference are identical before the first update. `kl` is negative at steps 2 and 5: it is a sample estimate (log-probabilities of the tokens that were actually drawn), so for a small batch it can dip below zero even though the true KL cannot. `policy_loss` is about 0 because whitened advantages average to 0 and the ratio is about 1, so the loss starts near 0 on every step whatever the reward. `clipfrac` is 0 because a learning rate of 2e-6 moves no ratio by 20% in two epochs. `len 64` and `eos 0.00`: an untrained model never samples end-of-text, so every response runs to the limit. The rewards jump around because the reward model is untrained too.

## Experiments

Each experiment below is a five-step stand-in run like the one above, with one value changed in a copy of `$R/config/ppo_config.json`. The copies were made with the same `json` approach as above and run with `--max_steps 5 --limit 50 --device mps`. The stand-in's numbers mean nothing in themselves; what matters is which column reacts.

1. **Turn off the KL penalty** (`"kl_coef": 0.0`). The `kl` column is still logged, because it is measured, not optimised. In the JSONL log, `mean_token_reward` becomes exactly the score spread over the tokens: at step 4 the reward was 0.9478 and `mean_token_reward` 0.01481, which is 0.9478 / 64. On a real model, a long run without the penalty is how reward hacking starts (Chapter 9).
2. **Bigger steps** (`"ppo_epochs": 4`, `"learning_rate": 1e-4`). On the stand-in, `clipfrac` still stayed at 0.000, but `kl` reached 0.030 at step 4 and 0.049 at step 5 (against 0.010 and -0.002 in the shipped run), and `policy_loss` moved to between -0.005 and -0.012 on every step. The later epochs push the ratios in the direction of the advantages, so the surrogate drops below zero. On the full model, watch for `clipfrac` rising as well.
3. **Repeat the detach experiment** with `detach_demo.py` at scales 1, 5 and 20. Only the "attached" line grows (0.33, 0.94, 3.51 in the runs for this chapter); the policy's line stays at 0.55.

## Exercises

1. In the GAE example, what would token 1's advantage be with `lam = 1.0` instead of 0.95?
<details><summary>Answer</summary>

With `lam = 1.0` (and `gamma = 1.0`) the advantages simply add up the deltas from the end. Token 3: 0.5. Token 2: 0.525 + 0.5 = 1.025. Token 1: 0.49 + 1.025 = 1.515. Equivalently, the return from token 1 is -0.01 + 0.025 + 2.0 = 2.015, minus its value 0.5 = 1.515.
</details>

2. Why is `policy_loss` near zero on every step, even when the reward is rising?
<details><summary>Answer</summary>

On the first epoch the ratio is exactly 1, so the loss is minus the mean of the whitened advantages, and whitening makes that mean 0. Later epochs pull it slightly below 0 (Experiment 2), but never by much. The loss value tells you nothing about how good the stories are; its gradient is what changes the policy. Watch `reward`, `kl` and the evaluation metrics instead.
</details>

3. A token has advantage -1 and its ratio after one update is 0.7. Does it still receive a gradient from the policy loss?
<details><summary>Answer</summary>

No. Unclipped is `-(-1) * 0.7 = 0.7`, clipped is `-(-1) * 0.8 = 0.8`. The maximum is the clipped term, a constant, so its gradient is zero: the token's probability has already fallen as far as PPO allows in one rollout.
</details>

4. The value head is detached. Why does `ppo_update` still call `clip_grad_norms` instead of a single `clip_grad_norm_(policy.parameters(), grad_clip)`?
<details><summary>Answer</summary>

A single clip computes one norm over the language model and the value head together and, when that norm is above `grad_clip`, scales every gradient by the same factor. The detach keeps the value loss from changing the direction of the language model's gradient, but through the shared norm it could still change its size. In the scale-20 run the value head's norm was 3.33 against 0.55 for the language model, and a shared clip at 1.0 would have cut the language model's gradient to 0.16. Clipping each part on its own leaves the language model at 0.55 and limits only the value head.
</details>

5. Why does the reward model score the last real token rather than the last position of the padded tensor?
<details><summary>Answer</summary>

Responses in a batch have different lengths and are right-padded with id 50256. The last position of a short row is padding; scoring there would read a hidden state that depends on how much padding the row got. The `attention_mask` tells the reward model where each row really ends.
</details>

## On this Mac / on the DGX

Measured on the M4 Max with the full 270M configuration and random weights. A PPO step with 2 prompts and 64 new tokens takes about 2.4 s on the Apple GPU (`mps`) and about 6.2 s on the CPU. The shipped setting, 8 prompts and 256 new tokens, takes about 30 s per step on `mps`, 94% of it sampling, so the 500 steps of [`config/ppo_config.json`](../config/ppo_config.json) take about 4 hours.

On the DGX GB10, after Chapters 5 and 6 have written `data/models/sft_model.pt` and `data/models/reward_model.pt`, the full run is:

```bash
python 06_ppo.py
```

That uses `config/ppo_config.json`, picks CUDA with bf16 autocast and float32 weights, writes `data/models/ppo_policy.pt` every 50 steps and at the end, and logs to W&B if you are logged in, otherwise to `data/models/ppo_log.jsonl`. Your DGX numbers will be faster than the Mac's; the results come from your own run. Run it inside `tmux` (Chapter 9 shows how). The script has no resume: if it stops, it starts again from `sft_model.pt`.

What to watch for in your run:

- `reward` creeping up over the first 50–100 steps while `kl` grows slowly. That is the normal shape.
- `kl` jumping by a large amount in a few steps, or `len` racing to 256 while `eos` falls to 0: the policy has found something the reward model likes that is not a story. Stop, check samples with Chapter 9's evaluation, and consider a larger `kl_coef`.
- `value_loss` not falling at all: the value head is not learning; check `value_lr`.
- `clipfrac` staying high (say above 0.2): steps are too big for this learning rate.

## Recap

- One PPO step: pick prompts, sample to end-of-text, score with the reward model, record old, reference and value estimates, shape rewards, run GAE, take `ppo_epochs` clipped steps.
- Log-probabilities are always computed in float32: bf16 rounds a ratio of 1.003 to 1.0 and puts errors of up to 0.07 into a log-softmax.
- The reward is a per-token KL penalty against the frozen SFT model, plus the score on the last response token.
- GAE gives each token its own credit; whitening makes advantages relative and scale-free.
- Clipping stops pushing a token once its probability ratio leaves `[0.8, 1.2]`; `clipfrac` reports how often that happens.
- The value head reads detached hidden states, so the value loss, which grows with the reward scale, can never rewrite the language model; it has its own learning rate, and `clip_grad_norms` clips its gradients separately so it cannot shrink the language model's step either.
- `policy_loss` is not a progress measure; watch `reward`, `kl`, `len` and `eos`.

Next: [Chapter 8 — RLHF with GRPO](08-grpo.md).
