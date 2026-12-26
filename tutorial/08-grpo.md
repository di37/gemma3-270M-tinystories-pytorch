# Chapter 8 — RLHF with GRPO

> You will replace PPO's value head with a simpler idea, compare each response with its siblings, and see exactly how the repository's GRPO loss turns that into a gradient.

**Time:** ~30 min reading, ~3 min running (plus a full run on the DGX).  **Prerequisite:** [Chapter 7 — RLHF with PPO](07-ppo.md).

## Why this matters

PPO's value head has to predict, at every token, how good the rest of the story will be. In this repository it is a single linear layer on detached features (Chapter 7), so its predictions are rough, and rough predictions make noisy advantages. It also adds a second loss, a second learning rate and a clipped value loss to tune.

GRPO (Group Relative Policy Optimization, introduced with DeepSeekMath in 2024) drops the value head. It asks the policy for several responses to the same prompt and uses the group's own average as the baseline: a response is good if it beat its siblings. Fewer parts, fewer hyper-parameters, and a baseline that is exact for that prompt rather than learned.

## The idea

[`07_grpo.py`](../07_grpo.py) calls `GRPOTrainer.from_args(args).fit()`; one step of `GRPOTrainer.train_step` ([`alignment/trainers/grpo.py`](../alignment/trainers/grpo.py)) does this:

1. Take `prompts_per_step` prompts (4) and repeat each one `group_size` times (4), giving 16 rows. The copies of one prompt are consecutive rows.
2. Sample a response for every row in one batch, exactly as PPO does.
3. Score every response with the reward model.
4. Within each group of 4, compute each response's **advantage**: its score minus the group mean, divided by the group's standard deviation.
5. Give every token of a response that same advantage.
6. Take `grpo_epochs` (2) gradient steps on a clipped loss plus a KL term.

The **group** is the set of responses to the same prompt. Because every response in a group answers the same prompt, the comparison removes how easy or hard that prompt is. A prompt that every response handles well gives everyone a high score, and the advantages are about how much better or worse each one did than the others.

Two more differences from PPO. The KL to the reference model is a term in the loss, not a penalty folded into the reward. And the loss is averaged over each response's tokens first, then over responses, so each response counts equally.

## Code tour

### Collecting groups

`GRPOTrainer.collect_groups` (excerpts leave out docstrings; `...` marks one):

```python
ctx = self.runtime.autocast()
repeated = [p for p in prompts for _ in range(self.cfg["group_size"])]
batch, responses, gen = sample_batch(self.model, repeated, sampling_settings(self.cfg), self.runtime.device,
                                     ctx)
scores = reward_scores(self.models.reward_model, batch, ctx)
rollout = {
    **batch,
    "old_logprobs": sequence_logprobs(self.model, batch["input_ids"], ctx),
    "ref_logprobs": sequence_logprobs(self.models.reference, batch["input_ids"], ctx),
    "scores": scores,
    "advantages": group_advantages(scores, self.cfg["group_size"]),
}
```

Everything else is shared with PPO: `RLModels` and `load_prompts` from [`alignment/rl/setup.py`](../alignment/rl/setup.py), and `select_prompts`, `sample_batch`, `pack`, `token_logprobs` in float32 and `reward_scores` from [`alignment/rl/rollout.py`](../alignment/rl/rollout.py). Both trainers inherit the step loop, logging and periodic saves from `BaseTrainer` ([`alignment/trainers/base.py`](../alignment/trainers/base.py)). Sampling uses temperature 1.0 and top-k 50, so the four copies of a prompt get four different responses.

### Group-normalised advantages

[`alignment/rl/grpo.py`](../alignment/rl/grpo.py) `group_advantages`:

```python
def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    ...
    groups = rewards.float().view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    return ((groups - mean) / (std + eps)).flatten()
```

As a formula, for response `i` in its group: `A_i = (r_i - mean(r_group)) / (std(r_group) + eps)`. Run it on two groups of four:

```python
from alignment.rl.grpo import group_advantages, grpo_loss, kl_k3

scores = torch.tensor([1.0, 2.0, 3.0, 6.0,   -2.0, -1.9, -2.1, -2.0])
print("advantages", group_advantages(scores, group_size=4))
print("same scores:", group_advantages(torch.tensor([5.0, 5.0, 5.0, 5.0]), group_size=4))
```

```
advantages tensor([-0.9258, -0.4629,  0.0000,  1.3887,  0.0000,  1.2232, -1.2232,  0.0000])
same scores: tensor([0., 0., 0., 0.])
```

Three things to notice:

- **Group A** (mean 3.0, standard deviation 2.16): the 6.0 response gets +1.39, the 1.0 gets -0.93. The 3.0 response is exactly average and gets 0, so it is neither pushed up nor down, even though its raw score is positive.
- **Group B** has scores within 0.1 of each other, but its advantages are as large as group A's (±1.22). Dividing by the standard deviation makes every group's advantages roughly the same size, however close its scores are. That is useful when the reward model's scale varies across prompts, but it also means GRPO takes tiny differences in score very seriously. A reward model that is noisy at the 0.1 level gives GRPO a noisy signal at full strength.
- **Equal scores** give zero advantage everywhere. That group teaches nothing; `eps` (1e-4) only prevents a division by zero.

### The k3 KL estimator

The KL term needs an estimate of `KL(pi || pi_ref)` from the tokens the policy actually sampled. PPO's log uses the simplest one, `log pi - log pi_ref` per token (call it k1). It averages to the true KL, but any single value can be negative; you saw `kl -0.009` in Chapter 7's stand-in log. A negative term in a loss would reward drifting away from the reference on some tokens.

GRPO uses the estimator usually called **k3**:

```python
def kl_k3(logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    ...
    log_ratio = ref_logprobs - logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0
```

With `x = ref - logp`, this is `e^x - x - 1`. That is never negative (the curve `e^x` lies above its tangent line `1 + x`), it is exactly 0 when the two models agree, and its average over samples from the policy is the true KL. Single tokens:

```
logp -1.0 ref -1.0  log-ratio (logp-ref) +0.00  k3 0.0000
logp -1.0 ref -1.1  log-ratio (logp-ref) +0.10  k3 0.0048
logp -1.0 ref -0.5  log-ratio (logp-ref) -0.50  k3 0.1487
logp -0.5 ref -2.0  log-ratio (logp-ref) +1.50  k3 0.7231
```

Small differences cost almost nothing (0.0048 for 0.1 in log space); large ones cost a lot. To check that both estimators really average to the KL, this check draws tokens from a 3-token policy `[0.5, 0.3, 0.2]` with reference `[0.4, 0.4, 0.2]` (script: `/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/08-grpo/snippets/k3_check.py`):

```
true KL 0.0253
k1 per sample [0.0, -0.288, 0.223, 0.0, -0.288, -0.288, 0.223, 0.223]  mean -0.0242
k3 per sample [0.0, 0.046, 0.023, 0.0, 0.046, 0.046, 0.023, 0.023]  mean 0.0258
1M samples: k1 mean 0.0253  k3 mean 0.0253
```

With a million samples both land on 0.0253. With 8 samples, k1 even gets the sign wrong (-0.0242), while every k3 value is positive and the mean (0.0258) is close. That lower spread is why k3 is used inside the loss.

### The loss: clip, KL, then two averages

`grpo_loss` in [`alignment/rl/grpo.py`](../alignment/rl/grpo.py):

```python
ratio = torch.exp(logprobs - old_logprobs)
adv = advantages.unsqueeze(1)
surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
kl = kl_k3(logprobs, ref_logprobs)
per_token = -surrogate + kl_coef * kl
per_response = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
return per_response.mean(), stats
```

The clipped surrogate is PPO's, written as a minimum of the two objectives instead of a maximum of their negatives; it behaves the same, with `clip_eps` 0.2. `adv.unsqueeze(1)` broadcasts each response's single advantage to all its tokens. Then the loss is averaged over each response's own tokens, and those per-response values are averaged over the batch.

The second average matters more than it looks. Take a 3-token response with advantage +1 and a 1-token response with advantage -1, at the moment the policy still equals the old and reference models:

```python
logp = torch.zeros(2, 3, requires_grad=True)
mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
loss, stats = grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor([1.0, -1.0]), mask, clip_eps=0.2, kl_coef=0.05)
loss.backward()
print("loss", loss.item(), "grad", logp.grad)
```

```
loss 0.0 grad tensor([[-0.1667, -0.1667, -0.1667],
        [ 0.5000,  0.0000,  0.0000]])
```

Each response's gradient adds up to the same size (3 × 0.1667 = 0.5), so the short response counts as much as the long one, and each of its tokens is pushed three times harder. PPO's `masked_mean` averages over all response tokens in the batch at once, so there every token has the same weight and long responses carry more of the gradient. The KL term adds nothing here because k3 and its gradient are both zero when the models agree.

### The update and the log

`grpo_update` (same file) is the same loop as PPO's minus the value loss: `grpo_epochs` steps, one `clip_grad_norm_` over the model at `grad_clip` 1.0 (there is no value head, so PPO's separate clips are not needed), AdamW with one learning rate (2e-6), built by `GRPOTrainer.setup_optimization`. The printed columns:

| Column | Meaning |
|---|---|
| `reward` | Mean reward-model score of all 16 responses |
| `group std` | Mean over groups of the standard deviation of the scores inside a group. Near 0 means the groups have nothing to compare and GRPO learns nothing |
| `loss` | The GRPO loss; like PPO's `policy_loss`, near 0 by construction, since advantages average to 0 in every group |
| `kl` | Mean k3 KL per response token. Never negative, unlike PPO's `kl` column, and per token rather than summed per response, so the two are not directly comparable |
| `clipfrac`, `len`, `eos`, `gen tokens/s`, `s/step` | As in PPO |

### PPO and GRPO side by side

| | PPO ([`06_ppo.py`](../06_ppo.py)) | GRPO ([`07_grpo.py`](../07_grpo.py)) |
|---|---|---|
| Baseline | Learned value head on detached hidden states | Mean score of the other responses to the same prompt |
| Advantage | Per token, from GAE, whitened over the batch | One per response, (score - group mean) / group std, shared by its tokens |
| KL to reference | A penalty in the per-token reward | A k3 term in the loss |
| Losses | Clipped surrogate + `vf_coef` × clipped value loss | Clipped surrogate + `kl_coef` × k3 |
| Averaging | Over all response tokens in the batch | Over each response's tokens, then over responses |
| Learning rates | 2e-6 (language model), 1e-4 (value head) | 2e-6 |
| Responses per step | 8 (8 prompts) | 16 (4 prompts × 4) |
| Extra memory | Value head (tiny) | None |
| Fails when | The value head cannot learn the returns | All responses in a group score the same |
| Shared | Prompts, sampling, float32 log-probs, `clip_eps` 0.2, 2 epochs, `kl_coef` 0.05, `grad_clip` 1.0 | |

The shipped configs keep the prompt slice, sampling settings, learning rate and KL strength the same, so Chapter 9 can compare the two fairly.

## Run it

As in Chapter 7, this run uses **a tiny untrained stand-in model, to show the pipeline runs; its numbers mean nothing**. It reuses the stand-in SFT model and reward model made in Chapter 7, with a config copy whose responses fit the stand-in's 256-token context:

```bash
cd /Users/ishamrashik/Desktop/gemma3-ppo-rlhf
S=/private/tmp/claude-501/s/223957603998/scratchpad/g3_smoke
P=/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/07-ppo
G=/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/08-grpo
mkdir -p $G/config
.venv/bin/python - <<EOF
import json
c=json.load(open("config/grpo_config.json")); c.update(max_new_tokens=64, logger="local", log_path="$G/grpo_log.jsonl")
json.dump(c, open("$G/config/grpo_config.json","w"), indent=2)
EOF
.venv/bin/python 07_grpo.py --config $G/config/grpo_config.json --model_config $S/config/model_config.json \
    --sft $P/sft_model.pt --reward_model $P/reward_model.pt --out $G/grpo_policy.pt \
    --max_steps 5 --limit 50 --device mps
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] 50 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to .../g3_tutorial_runs/08-grpo/grpo_log.jsonl
step 1/5 | reward +0.018 | group std 1.436 | loss -0.0001 | kl 0.0000 | clipfrac 0.000 | len 64 | eos 0.00 | gen 418 tokens/s | 2.8s/step
step 2/5 | reward +0.667 | group std 1.016 | loss -0.0000 | kl 0.0000 | clipfrac 0.000 | len 64 | eos 0.00 | gen 833 tokens/s | 1.5s/step
step 3/5 | reward +0.164 | group std 1.508 | loss -0.0001 | kl 0.0000 | clipfrac 0.000 | len 64 | eos 0.00 | gen 1085 tokens/s | 1.1s/step
step 4/5 | reward +0.110 | group std 1.241 | loss -0.0001 | kl 0.0000 | clipfrac 0.000 | len 64 | eos 0.00 | gen 965 tokens/s | 1.1s/step
step 5/5 | reward +0.045 | group std 0.950 | loss -0.0001 | kl 0.0000 | clipfrac 0.000 | len 64 | eos 0.00 | gen 605 tokens/s | 2.0s/step
[saved] .../g3_tutorial_runs/08-grpo/grpo_policy.pt at step 5
```

Step times varied between 1.1 and 2.8 s; the stand-in is so small that start-up work and anything else using the GPU dominate, so ignore the timings. The printed `kl` rounds to 0.0000; the JSONL log shows the real values, for example `1.85e-06` at step 1 and `3.76e-06` at step 2, positive as k3 promises. `group std` is between 0.95 and 1.51: the untrained reward model gives quite different scores to four samples of the same prompt, so the groups do have something to compare. `len 64` and `eos 0.00` have the same cause as in Chapter 7: an untrained model never samples end-of-text.

## Experiments

Both use a copy of `$G/config/grpo_config.json` with two values changed, run for 3 steps with `--max_steps 3 --limit 50 --device mps`.

1. **A group of one** (`"group_size": 1`, `"prompts_per_step": 16`). Every row printed `group std 0.000 | loss +0.0000 | kl 0.0000`. With one response per prompt, every advantage is zero, the KL term and its gradient are zero at the start, so the gradient is zero and AdamW does not move the weights. Comparing the saved model with the SFT model, the largest weight difference is exactly `0.0`. GRPO needs at least two responses per prompt to learn anything.
2. **Bigger groups** (`"group_size": 8`, `"prompts_per_step": 2`): still 16 responses per step, but fewer prompts. `group std` was 1.03–1.15, and the largest weight change after 3 steps was `1.2e-05`, so the model did move. Bigger groups give a better baseline per prompt; more prompts give more variety per step. The shipped 4 × 4 is a middle ground.

## Exercises

1. A group's scores are `[0.0, 0.0, 0.0, 1.0]`. Which responses get pushed up, which down, and what does the 1.0 response get?
<details><summary>Answer</summary>

Mean 0.25, sample standard deviation 0.5. The 1.0 response gets (1.0 - 0.25) / 0.5 = +1.5 and each 0.0 response gets -0.25 / 0.5 = -0.5; `group_advantages` returns `[-0.4999, -0.4999, -0.4999, 1.4997]`, the small shortfall coming from `eps`. One is pushed up strongly, three are pushed down gently, and the advantages sum to 0.
</details>

2. Why can't GRPO simply use `log pi - log pi_ref` (k1) per token as its KL loss term?
<details><summary>Answer</summary>

Individual k1 values are negative whenever the policy gives a sampled token less probability than the reference does. In a loss, a negative KL term rewards moving away from the reference on those tokens. k3 is never negative, zero only when the two agree, and has lower spread over a small batch (the 8-sample check: k1 mean -0.0242, k3 mean 0.0258, true 0.0253).
</details>

3. In the shipped configs, how many responses does each method sample per step, and how many distinct prompts does each see in 500 steps?
<details><summary>Answer</summary>

PPO: `batch_size` 8 responses per step, 8 prompts, so 4,000 prompts in 500 steps. GRPO: `prompts_per_step` 4 × `group_size` 4 = 16 responses, 4 prompts, so 2,000 prompts in 500 steps. Both pools have 5,000 prompts, so neither repeats a prompt.
</details>

4. A 200-token response and a 20-token response have the same advantage. In GRPO's loss, how does the push on one token of the short response compare with one token of the long one? And in PPO?
<details><summary>Answer</summary>

In GRPO each response's per-token loss is divided by its own length, so a token of the 20-token response is pushed 10 times harder than a token of the 200-token response, and the two responses get the same total push. In PPO, `masked_mean` divides by the total number of response tokens in the batch, so every token gets the same weight and the long response gets 10 times the total push.
</details>

## On this Mac / on the DGX

GRPO timing on this Mac was not measured at the full size. Generation dominates the step as in PPO (Chapter 7: about 30 s for 8 prompts × 256 new tokens on `mps`, 94% of it sampling), and GRPO samples 16 rows per step in one batch instead of PPO's 8, so a step will probably take longer; how much depends on how well the GPU fills the larger batch. Measure it with the `s/step` column.

On the DGX GB10, after `data/models/sft_model.pt` and `data/models/reward_model.pt` exist:

```bash
python 07_grpo.py
```

It uses [`config/grpo_config.json`](../config/grpo_config.json) (500 steps), writes `data/models/grpo_policy.pt` every 50 steps and at the end, and logs to W&B or `data/models/grpo_log.jsonl`. Like PPO, it has no resume. Results come from your own run. What to watch for:

- `group std` staying well above 0. If it falls towards 0, the policy has become nearly deterministic for these prompts, or the reward model can no longer tell its responses apart, and learning stops.
- `reward` trending up while `kl` grows slowly from 0.
- `len` and `eos`, exactly as for PPO: a run where stories stop ending is chasing the reward model, not writing better stories.

## Recap

- GRPO samples `group_size` responses per prompt and uses the group's mean as the baseline, so it needs no value head.
- Each response's advantage is `(score - group mean) / (group std + eps)`, shared by all its tokens; groups with equal scores contribute nothing.
- Dividing by the group's standard deviation makes small score differences count as much as large ones.
- The KL to the reference is a loss term estimated with k3, `e^x - x - 1`, which is never negative and averages to the true KL.
- The loss is averaged per response, then per batch, so every response counts equally regardless of length.
- With `group_size` 1 GRPO cannot learn: the weights did not move at all.

Next: [Chapter 9 — Evaluation, reward hacking and running it all on the DGX](09-evaluation.md).
