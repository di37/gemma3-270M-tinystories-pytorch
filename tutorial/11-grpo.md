# Chapter 11 — RLHF with GRPO

> You will replace PPO's value head with a simpler idea, compare each response with its siblings, run it on your own models, and set its log next to Chapter 10's.

**Time:** ~40 min reading, ~10 min running on `tiny` (the GRPO stage on `small` takes about 23 min on an Apple M4 Max GPU). **Needs:** Chapter 9 outputs (`runs/tutorial/$SIZE/sft/sft_model.pt` and `runs/tutorial/$SIZE/reward_model/reward_model.pt`); Chapter 10's PPO policy only for the comparisons.

## Why this matters

PPO's value head has to predict, at every token, how good the rest of the story will be. Here it is a single linear layer on detached features (Chapter 10), so its predictions are rough, and rough predictions make noisy advantages. It also adds a second loss, a second learning rate, a clipped value loss and a separate gradient clip.

GRPO (Group Relative Policy Optimization, introduced with DeepSeekMath in 2024) drops the value head. It asks the policy for several responses to the same prompt and uses the group's own average as the baseline: a response is good if it beat its siblings. Fewer parts, fewer hyper-parameters, and a baseline that is exact for that prompt rather than learned. On the `small` chain it raised the reward-model score further than PPO did, and it failed in a different way: its stories stopped ending.

## The idea

[`07_grpo.py`](../07_grpo.py) calls `GRPOTrainer.from_args(args).fit()`; one step of `GRPOTrainer.train_step` ([`alignment/trainers/grpo.py`](../alignment/trainers/grpo.py)) does this:

1. Take `prompts_per_step` prompts (4 in `small` and `full`) and repeat each one `group_size` times (4), giving 16 rows. The copies of one prompt are consecutive rows.
2. Sample a response for every row in one batch, exactly as PPO does (the KV cache switch included).
3. Score every response with the reward model.
4. Within each group, compute each response's **advantage**: its score minus the group mean, divided by the group's standard deviation.
5. Give every token of a response that same advantage.
6. Take `grpo_epochs` (2) gradient steps on a clipped loss plus a KL term (plus the optional entropy bonus).

The **group** is the set of responses to the same prompt. Because every response in a group answers the same prompt, the comparison removes how easy or hard that prompt is: a prompt that every response handles well gives everyone a high score, and the advantages are only about how much better or worse each one did than the others.

**Figure:** One GRPO step: every prompt is sampled `group_size` times, and each response is judged against its own group instead of a value head

```mermaid
flowchart LR
  P[prompts_per_step prompts] --> X[Repeat each one group_size times]
  X --> S[Policy samples one response per row]
  S --> R[Reward model scores each response]
  R --> A[Advantage = score minus group mean, over group std]
  S --> L[Old and reference log-probs]
  A --> U[grpo_epochs updates: clipped surrogate plus k3 KL]
  L --> U
```

Two more differences from PPO. The KL to the reference model is a term in the loss, not a penalty folded into the reward. And the loss is averaged over each response's tokens first, then over responses, so each response counts equally whatever its length.

## Code tour

Code excerpts leave out the Google-style docstrings; `...` marks one. The scripts this section runs need no checkpoint; run them from the repository root.

### Collecting groups

`GRPOTrainer.collect_groups`:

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

Everything else is shared with PPO: `RLModels` and `load_prompts` from [`alignment/rl/setup.py`](../alignment/rl/setup.py); `select_prompts`, `sample_batch`, `sampling_settings` (so `use_kv_cache` and `top_p` work the same), `pack`, float32 `token_logprobs` and `reward_scores` from [`alignment/rl/rollout.py`](../alignment/rl/rollout.py); the step loop, logging and periodic saves from `BaseTrainer`. Sampling uses temperature 1.0 and top-k 50, so the four copies of a prompt get four different responses.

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

As a formula, for response `i` in its group: `A_i = (r_i - mean(r_group)) / (std(r_group) + eps)`. [`tutorial/code/grpo/grpo_demo.py`](code/grpo/grpo_demo.py) runs it on two groups of four, then on a group with equal scores, then shows the k3 values and the loss gradient discussed below:

```bash
.venv/bin/python tutorial/code/grpo/grpo_demo.py
```

```
advantages tensor([-0.9258, -0.4629,  0.0000,  1.3887,  0.0000,  1.2232, -1.2232,  0.0000])
same scores: tensor([0., 0., 0., 0.])
logp -1.0 ref -1.0  log-ratio (logp-ref) +0.00  k3 0.0000
logp -1.0 ref -1.1  log-ratio (logp-ref) +0.10  k3 0.0048
logp -1.0 ref -0.5  log-ratio (logp-ref) -0.50  k3 0.1487
logp -0.5 ref -2.0  log-ratio (logp-ref) +1.50  k3 0.7231
loss 0.0 grad tensor([[-0.1667, -0.1667, -0.1667],
        [ 0.5000,  0.0000,  0.0000]])
```

The scores were `[1.0, 2.0, 3.0, 6.0]` for prompt A and `[-2.0, -1.9, -2.1, -2.0]` for prompt B. Three things to notice:

- **Group A** (mean 3.0, standard deviation 2.16): the 6.0 response gets +1.39, the 1.0 gets -0.93. The 3.0 response is exactly average and gets 0, so it is neither pushed up nor down, even though its raw score is positive.
- **Group B** has scores within 0.1 of each other, but its advantages are as large as group A's (±1.22). Dividing by the standard deviation makes every group's advantages about the same size, however close its scores are. That is useful when the reward model's scale varies across prompts, but it also means GRPO takes tiny differences in score very seriously: a reward model that is noisy at the 0.1 level gives GRPO a noisy signal at full strength.
- **Equal scores** give zero advantage everywhere. That group teaches nothing; `eps` (1e-4) only prevents a division by zero.

### The k3 KL estimator

The KL term needs an estimate of `KL(pi || pi_ref)` from the tokens the policy actually sampled. PPO's log uses the simplest one, `log pi - log pi_ref` per token (call it k1). It averages to the true KL, but single values can be negative; you saw Chapter 10's `kl` column dip below zero, and go steadily negative under a strong entropy bonus. In a loss, a negative term would reward drifting away from the reference on some tokens.

GRPO uses the estimator usually called **k3**:

```python
def kl_k3(logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    ...
    log_ratio = ref_logprobs - logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0
```

With `x = ref - logp`, this is `e^x - x - 1`. It is never negative (the curve `e^x` lies above its tangent line `1 + x`), exactly 0 when the two models agree, and its average over samples from the policy is the true KL. In the demo's output above, small differences cost almost nothing (0.0048 for 0.1 in log space) and large ones cost a lot (0.72 for 1.5). [`tutorial/code/grpo/k3_check.py`](code/grpo/k3_check.py) checks that both estimators really average to the KL, by drawing tokens from a 3-token policy `[0.5, 0.3, 0.2]` with reference `[0.4, 0.4, 0.2]`:

```bash
.venv/bin/python tutorial/code/grpo/k3_check.py
```

```
true KL 0.0253
k1 per sample [0.0, -0.288, 0.223, 0.0, -0.288, -0.288, 0.223, 0.223]  mean -0.0242
k3 per sample [0.0, 0.046, 0.023, 0.0, 0.046, 0.046, 0.023, 0.023]  mean 0.0258
1M samples: k1 mean 0.0253  k3 mean 0.0253
```

With a million samples both land on 0.0253. With 8 samples, k1 even gets the sign wrong (-0.0242), while every k3 value is positive and the mean (0.0258) is close. That lower spread is why k3 is used inside the loss.

### The loss: clip, KL, entropy, then two averages

`grpo_loss` in [`alignment/rl/grpo.py`](../alignment/rl/grpo.py):

```python
ratio = torch.exp(logprobs - old_logprobs)
adv = advantages.unsqueeze(1)
surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
kl = kl_k3(logprobs, ref_logprobs)
per_token = -surrogate + kl_coef * kl
if entropy is not None:
    per_token = per_token - entropy_coef * entropy
per_response = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
```

and the function returns `per_response.mean()` with the logged statistics. The clipped surrogate is PPO's, written as a minimum of the two objectives instead of a maximum of their negatives; it behaves the same, with `clip_eps` 0.2. `adv.unsqueeze(1)` broadcasts each response's single advantage to all its tokens. The entropy term is the same bonus as in PPO (`token_entropy` from [`alignment/rl/entropy.py`](../alignment/rl/entropy.py), only computed when `entropy_coef > 0`), but here it sits inside the per-token loss, so the logged `loss` includes it.

The two averages matter more than they look. The last lines of the demo took a 3-token response with advantage +1 and a 1-token response with advantage -1, at the moment the policy still equals the old and reference models. Each response's gradient adds up to the same size (3 × 0.1667 = 0.5), so the short response counts as much as the long one, and each of its tokens is pushed three times harder. PPO's `masked_mean` averages over all response tokens in the batch at once, so there every token has the same weight and long responses carry more of the gradient. The KL term adds nothing here because k3 and its gradient are both zero when the models agree.

### The update and the log

`grpo_update` (same file) is PPO's loop minus the value loss: `grpo_epochs` steps, one `clip_grad_norm_` over the model at `grad_clip` 1.0 (there is no value head, so PPO's separate clips are not needed; with `bf16_master` it clips the float32 master gradients), AdamW with one learning rate, built by `GRPOTrainer.setup_optimization`. The printed columns:

**Table:** The columns of a GRPO log line that differ from PPO's

| Column | Meaning |
|---|---|
| `reward` | Mean reward-model score of all `prompts_per_step × group_size` responses |
| `group std` | Mean over groups of the standard deviation of the scores inside a group. Near 0 means the groups have nothing to compare and GRPO learns nothing |
| `loss` | The GRPO loss; like PPO's `policy_loss` near 0 by construction (advantages average to 0 in every group), shifted by `-entropy_coef × entropy` when the bonus is on |
| `kl` | Mean k3 KL per response token. Never negative, and per token rather than summed per response, so it is not directly comparable with PPO's `kl` |
| `clipfrac`, `len`, `eos`, `gen tokens/s`, `s/step`, `entropy` | As in PPO |

### PPO and GRPO side by side

**Table:** PPO and GRPO in this repository, as configured by every preset

| | PPO ([`06_ppo.py`](../06_ppo.py)) | GRPO ([`07_grpo.py`](../07_grpo.py)) |
|---|---|---|
| Baseline | Learned value head on detached hidden states | Mean score of the other responses to the same prompt |
| Advantage | Per token, from GAE, whitened over the batch | One per response, (score - group mean) / group std, shared by its tokens |
| KL to reference | k1 penalty in the per-token reward | k3 term in the loss |
| Losses | Clipped surrogate + `vf_coef` × clipped value loss (- entropy bonus) | Clipped surrogate + `kl_coef` × k3 (- entropy bonus) |
| Averaging | Over all response tokens in the batch | Over each response's tokens, then over responses |
| Learning rates | Policy and value head (`full`: 2e-6 and 1e-4) | Policy only (`full`: 2e-6) |
| Gradient clipping | Language model and value head separately | One clip over the model |
| Responses per step (`small`, `full`) | 8 (8 prompts) | 16 (4 prompts × 4) |
| Fails when | The value head cannot learn the returns | All responses in a group score the same |
| Shared | Prompt slice, sampling, float32 log-probs, `clip_eps` 0.2, 2 epochs, `kl_coef` 0.05, `grad_clip` 1.0, `use_kv_cache`, `entropy_coef` | |

The presets keep the prompt slice, sampling settings, learning rate and KL strength the same, so Chapter 12 can compare the two fairly.

## Run it

Every command runs from the repository root. Set the preset and the device:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

### Before you start

GRPO needs the SFT model and the reward model, not PPO's policy. This replays any missing earlier stage:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto reward_model --device "$DEVICE"
```

```
[rebuild] pretrain: runs/tutorial/small/pretrain/best_model_params.pt exists, skipped (--force runs it again)
[rebuild] sft: runs/tutorial/small/sft/sft_model.pt exists, skipped (--force runs it again)
[rebuild] reward_model: runs/tutorial/small/reward_model/reward_model.pt exists, skipped (--force runs it again)
```

### The GRPO stage of the chain

```bash
.venv/bin/python 07_grpo.py --config config/sizes/$SIZE/grpo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo/grpo_policy.pt --device "$DEVICE"
```

With `SIZE=tiny` on the CPU (20 steps of 2 prompts × 4):

```
[runtime] device=cpu dtype=float32 (weights float32)
[data] 200 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to runs/tutorial/tiny/grpo/grpo_log.jsonl
step 1/20 | reward +0.387 | group std 0.754 | loss -0.0004 | kl 0.0000 | clipfrac 0.000 | len 54 | eos 0.25 | gen 38 tokens/s | 13.4s/step
step 2/20 | reward +0.462 | group std 0.353 | loss -0.0002 | kl 0.0000 | clipfrac 0.000 | len 46 | eos 0.62 | gen 22 tokens/s | 20.1s/step
...
step 19/20 | reward +1.050 | group std 0.902 | loss -0.0001 | kl 0.0001 | clipfrac 0.000 | len 32 | eos 0.62 | gen 36 tokens/s | 8.0s/step
step 20/20 | reward +0.283 | group std 0.355 | loss -0.0002 | kl 0.0000 | clipfrac 0.000 | len 35 | eos 0.75 | gen 45 tokens/s | 7.3s/step
[saved] runs/tutorial/tiny/grpo/grpo_policy.pt at step 20
```

The step times (7–30 s over the whole run) are from a machine busy with other work; on an idle one the same run took about 1.2 s per step. The reward and loss columns repeat exactly on the CPU: this run matched an earlier one to every digit. The printed `kl` rounds to 0.0000 on `tiny`; the JSONL log has the real, always positive values (4.1e-05 at step 20). `group std` stays between 0.22 and 1.47: the four samples of a prompt score differently, so the groups have something to compare.

### The small run: rewards up, endings down

The `small` chain's GRPO log (produced by `tutorial/code/rebuild.py --size small` on an Apple M4 Max), averaged over windows of 20 steps with Chapter 10's script:

```bash
.venv/bin/python tutorial/code/ppo/log_summary.py runs/tutorial/$SIZE/grpo/grpo_log.jsonl --window 20
```

With `SIZE=small`:

```
    steps     reward         kl  group_std        eos        len   clipfrac      tok/s     s/step
     1-20      2.959      0.008      3.282      0.912    178.984      0.000    267.007     11.577
    21-40      3.947      0.022      2.900      0.878    193.959      0.000    267.268     12.577
    41-60      1.811      0.029      2.644      0.762    202.522      0.000    245.389     14.302
    61-80      0.767      0.034      2.480      0.391    237.450      0.000    260.387     16.026
   81-100      1.339      0.041      2.895      0.566    224.528      0.000    261.595     15.099
      max      7.709      0.053      5.276      1.000    253.562      0.001    327.905     23.757
```

Read it with Chapter 10's PPO table in mind:

- `kl` (k3, per token) grows steadily to 0.041 in the last window, a little below PPO's roughly 0.07 per token (13.3 summed over about 190 tokens). The two runs moved the policy by a similar amount; GRPO's whole-model weight change was a little smaller (relative change 0.00048 against PPO's 0.00078; see "Experiments").
- `group std` falls from 3.3 to about 2.5–2.9 but never near 0: the groups kept something to compare.
- `eos` holds near 0.9 for 40 steps, then falls late, to 0.39 in steps 61–80, while `len` climbs to 237 of the 256 allowed tokens. More and more stories ran to the limit without ending. PPO's `eos` dipped in the middle and recovered; GRPO's stayed down.
- The training `reward` peaks early (steps 21–40) and then sinks while stories stop ending. The evaluation (Chapter 12), with one seed and sharper sampling for every model, gives GRPO the highest reward-model score of the three: 3.192, against PPO's 1.632 and SFT's 0.361. Its end-of-text rate there is 0.73 against SFT's 0.95, and its mean length 215 tokens against 175. Its word coverage (0.047) is a little below SFT's (0.053) but well above PPO's (0.027).
- A step took 13.9 s on average (16 responses instead of 8), so the 100 steps took 23 minutes; sampling was 93% of it, as in PPO.

So the two algorithms, from the same SFT and reward model, failed differently: PPO lost the prompt's words, GRPO lost the endings. Both raised the score the reward model gives. Chapter 12 reads their stories.

How much did each policy sharpen? Chapter 10's entropy script, with no `--checkpoint`, measures every chain policy that exists:

```bash
.venv/bin/python tutorial/code/ppo/policy_entropy.py --size "$SIZE" --device "$DEVICE"
```

With `SIZE=small` (Apple GPU):

```
[data] 16 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
checkpoint                                          entropy     len    eos
runs/tutorial/small/sft/sft_model.pt                  2.719   193.1   0.88
runs/tutorial/small/ppo/ppo_policy.pt                 2.732   183.0   1.00
runs/tutorial/small/grpo/grpo_policy.pt               2.924   229.9   0.62
```

Neither run collapsed; GRPO's policy is, if anything, more spread out (2.92 nats) than the SFT model (2.72), and on these 16 prompts it again writes longer stories that end less often. With `SIZE=tiny` the three rows are 10.260, 10.254 and 10.260: the `tiny` policies barely moved.

## Experiments

These use Chapter 10's [`tutorial/code/ppo/config_variant.py`](code/ppo/config_variant.py), which writes a changed copy of the preset's config to its own folder under `runs/tutorial/$SIZE/`, and [`tutorial/code/grpo/weight_change.py`](code/grpo/weight_change.py), which compares a checkpoint's weights with your SFT model's.

### 1. A group of one

With `group_size` 1 every response is its own group, so every advantage is zero. Run 3 steps with 8 prompts of one response each:

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage grpo \
      --name grpo_group1 --set group_size=1 --set prompts_per_step=8)
.venv/bin/python 07_grpo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo_group1/grpo_policy.pt --max_steps 3 --device "$DEVICE"
.venv/bin/python tutorial/code/grpo/weight_change.py --size "$SIZE" \
    runs/tutorial/$SIZE/grpo/grpo_policy.pt runs/tutorial/$SIZE/grpo_group1/grpo_policy.pt
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/grpo_group1/grpo_config.json (group_size=1, prompts_per_step=8)
[runtime] device=cpu dtype=float32 (weights float32)
[data] 200 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to runs/tutorial/tiny/grpo_group1/grpo_log.jsonl
step 1/3 | reward +0.400 | group std 0.000 | loss +0.0000 | kl 0.0000 | clipfrac 0.000 | len 54 | eos 0.25 | gen 34 tokens/s | 14.6s/step
step 2/3 | reward +0.465 | group std 0.000 | loss +0.0000 | kl 0.0000 | clipfrac 0.000 | len 46 | eos 0.62 | gen 26 tokens/s | 16.0s/step
step 3/3 | reward +0.603 | group std 0.000 | loss +0.0000 | kl 0.0000 | clipfrac 0.000 | len 34 | eos 0.75 | gen 21 tokens/s | 14.8s/step
[saved] runs/tutorial/tiny/grpo_group1/grpo_policy.pt at step 3
runs/tutorial/tiny/grpo/grpo_policy.pt: largest change 0.00072, relative change 0.000237, 29/29 weight tensors changed
runs/tutorial/tiny/grpo_group1/grpo_policy.pt: largest change 0, relative change 0, 0/29 weight tensors changed
```

The chain's GRPO policy moved every weight tensor; the group-of-one run moved none, not by a single bit. Every advantage is zero, and at the start the policy equals the reference, so the k3 term and its gradient are zero too: the gradient is exactly zero, and AdamW leaves the weights alone. GRPO needs at least two responses per prompt to learn anything. (PPO has no such problem with one response per prompt: its baseline is the value head.)

For the `small` chain, the same script compares the two RL policies with the SFT model:

```bash
.venv/bin/python tutorial/code/grpo/weight_change.py --size "$SIZE" \
    runs/tutorial/$SIZE/ppo/ppo_policy.pt runs/tutorial/$SIZE/grpo/grpo_policy.pt
```

With `SIZE=small`:

```
runs/tutorial/small/ppo/ppo_policy.pt: largest change 0.00307, relative change 0.00078, 81/81 weight tensors changed
runs/tutorial/small/grpo/grpo_policy.pt: largest change 0.00204, relative change 0.00048, 81/81 weight tensors changed
```

Both runs changed the weights by less than a tenth of a percent in total, yet both changed the reward-model score several-fold. Small weight changes are enough to find a reward model's blind spots.

### 2. Bigger groups, fewer prompts

Keep 8 responses per step on `tiny`, but as one prompt × 8 instead of 2 × 4:

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage grpo \
      --name grpo_group8 --set group_size=8 --set prompts_per_step=1)
.venv/bin/python 07_grpo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo_group8/grpo_policy.pt --max_steps 5 --device "$DEVICE"
.venv/bin/python tutorial/code/grpo/weight_change.py --size "$SIZE" runs/tutorial/$SIZE/grpo_group8/grpo_policy.pt
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/grpo_group8/grpo_config.json (group_size=8, prompts_per_step=1)
...
step 1/5 | reward +0.379 | group std 0.812 | loss -0.0004 | kl 0.0000 | clipfrac 0.000 | len 54 | eos 0.25 | gen 219 tokens/s | 2.4s/step
...
step 5/5 | reward +0.803 | group std 0.543 | loss -0.0001 | kl 0.0000 | clipfrac 0.000 | len 60 | eos 0.38 | gen 385 tokens/s | 1.6s/step
[saved] runs/tutorial/tiny/grpo_group8/grpo_policy.pt at step 5
runs/tutorial/tiny/grpo_group8/grpo_policy.pt: largest change 0.000201, relative change 0.000108, 29/29 weight tensors changed
```

A bigger group gives a better baseline for its prompt (the mean of 8 scores is less noisy than the mean of 4); more prompts give more variety per step. The presets' 4 × 4 is a middle ground. With `SIZE=small` this experiment samples 8 responses per step instead of 16, so each step is faster; compare the `group std` column with the chain run's.

### 3. The entropy bonus in GRPO

```bash
CFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage grpo \
      --name grpo_entropy --set entropy_coef=0.01)
.venv/bin/python 07_grpo.py --config "$CFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo_entropy/grpo_policy.pt --max_steps 5 --device "$DEVICE"
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/grpo_entropy/grpo_config.json (entropy_coef=0.01)
[runtime] device=cpu dtype=float32 (weights float32)
[data] 200 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
[logger] W&B not configured; logging to runs/tutorial/tiny/grpo_entropy/grpo_log.jsonl
step 1/5 | reward +0.387 | group std 0.754 | loss -0.1027 | kl 0.0000 | clipfrac 0.000 | len 54 | eos 0.25 | gen 43 tokens/s | 11.9s/step | entropy 10.231
step 2/5 | reward +0.462 | group std 0.353 | loss -0.1028 | kl 0.0000 | clipfrac 0.000 | len 46 | eos 0.62 | gen 44 tokens/s | 10.0s/step | entropy 10.261
step 3/5 | reward +0.603 | group std 0.273 | loss -0.1027 | kl 0.0000 | clipfrac 0.000 | len 39 | eos 0.75 | gen 69 tokens/s | 5.8s/step | entropy 10.263
step 4/5 | reward +1.045 | group std 0.905 | loss -0.1028 | kl 0.0000 | clipfrac 0.000 | len 48 | eos 0.38 | gen 73 tokens/s | 5.2s/step | entropy 10.271
step 5/5 | reward +0.815 | group std 0.533 | loss -0.1028 | kl 0.0000 | clipfrac 0.000 | len 60 | eos 0.38 | gen 123 tokens/s | 5.2s/step | entropy 10.269
[saved] runs/tutorial/tiny/grpo_entropy/grpo_policy.pt at step 5
```

The `loss` column jumped from about -0.0002 to -0.1027. Nothing broke: GRPO's loss includes the bonus, and `0.01 × 10.26 = 0.1026`. Read GRPO's `loss` minus `-entropy_coef × entropy` when you compare runs with and without the bonus. The rewards and lengths almost match the chain run's first five steps (0.603 against 0.605 at step 3): with `entropy_coef` 0.01 the bonus moves the policy only a little.

## Exercises

1. A group's scores are `[0.0, 0.0, 0.0, 1.0]`. Which responses get pushed up, which down, and what does the 1.0 response get?

<details><summary>Answer</summary>

Mean 0.25, sample standard deviation 0.5. The 1.0 response gets (1.0 - 0.25) / 0.5 = +1.5 and each 0.0 response gets -0.25 / 0.5 = -0.5 (`group_advantages` returns about `[-0.4999, -0.4999, -0.4999, 1.4997]`, the shortfall coming from `eps`). One is pushed up strongly, three are pushed down gently, and the advantages sum to 0.
</details>

2. Why can't GRPO simply use `log pi - log pi_ref` (k1) per token as its KL loss term?

<details><summary>Answer</summary>

Individual k1 values are negative whenever the policy gives a sampled token less probability than the reference does. In a loss, a negative KL term rewards moving away from the reference on those tokens. k3 is never negative, zero only when the two agree, and has lower spread over a small batch (the 8-sample check: k1 mean -0.0242, k3 mean 0.0258, true 0.0253).
</details>

3. In the `full` preset, how many responses does each method sample per step, and how many distinct prompts does each see in 500 steps?

<details><summary>Answer</summary>

PPO: `batch_size` 8 responses per step from 8 prompts, so 4,000 prompts in 500 steps. GRPO: `prompts_per_step` 4 × `group_size` 4 = 16 responses from 4 prompts, so 2,000 prompts in 500 steps. Both pools have 5,000 prompts, so neither repeats a prompt; GRPO samples twice as many responses for half as many prompts.
</details>

4. A 200-token response and a 20-token response have the same advantage. In GRPO's loss, how does the push on one token of the short response compare with one token of the long one? And in PPO?

<details><summary>Answer</summary>

In GRPO each response's per-token loss is divided by its own length, so a token of the 20-token response is pushed 10 times harder than a token of the 200-token response, and the two responses get the same total push. In PPO, `masked_mean` divides by the total number of response tokens in the batch, so every token gets the same weight and the long response gets 10 times the total push.
</details>

5. On `small`, GRPO's `eos` fell to 0.39 in steps 61–80. Which part of GRPO could have made the reward model's preference for long stories bite harder than in PPO?

<details><summary>Answer</summary>

Dividing by the group's standard deviation. If the reward model gives a running-on story even slightly more than a story that ends, that small difference becomes a full-size advantage (about ±1) inside every group, step after step. PPO's whitening is over the whole batch's tokens and mixed with the value head's estimates, so a small score difference stays smaller there. Chapter 9's "longer wins" shortcut is the kind of preference to suspect.
</details>

## Troubleshooting

- **`group std 0.000` on every step**: `group_size` is 1 (see Experiment 1), or the reward model gives every response the same score. The model will not move.
- **`loss` is about `-entropy_coef × 10` on `tiny`**: the entropy bonus is on; the loss includes it (Experiment 3).
- **Out of memory on a GPU**: GRPO's batch is `prompts_per_step × group_size` rows, twice PPO's at the presets' settings; the logits alone are rows × tokens × 50,257 floats (Chapter 12's memory arithmetic). Lower `prompts_per_step` before `group_size`.
- **`no prompt fits`, missing checkpoints, slow steps, runs that stopped half-way**: as for PPO (Chapter 10); `use_kv_cache` works the same here, and GRPO has no resume either.

## On your hardware

**Mac (Apple GPU).** Measured on an Apple M4 Max: the `small` GRPO stage took 23 minutes of steps (13.9 s per step of 16 responses, 93% of it sampling), against PPO's 12.5 minutes for 8 responses per step. GRPO at the full 270M size was not timed here; at 16 responses per step expect a step to take longer than PPO's, and measure it with the `s/step` column. Setting `"use_kv_cache": true` speeds up the sampling that dominates it (Chapter 10, Experiment 2).

**Linux, NVIDIA DGX GB10 and RTX 4090.** The `full` run, inside `tmux` (Chapter 12 has the whole chain):

<!-- skip-check: full 270M GRPO, 500 steps, hours on a large GPU -->
```bash
SIZE=full
.venv/bin/python 07_grpo.py --config config/sizes/$SIZE/grpo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo/grpo_policy.pt --device cuda
```

Memory, from Chapter 12's arithmetic for `full`: the same 2.63 GB for the trained model and 1.32 GB for the frozen reference and reward model as PPO, but 3.00 GB for one forward pass's logits (16 rows instead of 8), about 7.1 GB before the backward pass's activations. No NVIDIA timings are quoted because none were measured. Watch `nvidia-smi` in the first steps, then `group std` (well above 0), `kl` (slowly up from 0), and `len` and `eos` against the SFT model's: on `small`, `eos` was the first sign of trouble.

## Recap

- GRPO samples `group_size` responses per prompt and uses the group's mean as the baseline, so it needs no value head, no value loss and no second learning rate.
- Each response's advantage is `(score - group mean) / (group std + eps)`, shared by all its tokens; groups with equal scores contribute nothing, and with `group_size` 1 not a single weight moved.
- Dividing by the group's standard deviation makes small score differences count as much as large ones.
- The KL to the reference is a loss term estimated with k3, `e^x - x - 1`, which is never negative and averages to the true KL; the logged `kl` is per token.
- The loss is averaged per response, then per batch, so every response counts equally whatever its length; the optional entropy bonus is part of the logged loss.
- On `small`, GRPO raised the reward-model score to 3.192 (PPO 1.632, SFT 0.361) while its stories stopped ending (end-of-text rate 0.73 against 0.95): a different failure from PPO's from the same reward model.

Next: [Chapter 12 — Evaluation, and the full runs](12-evaluation.md).
