# Chapter 9 — The reward model

> You will build a model that reads a prompt and a story and returns one number for how good the story is, trained only on pairs that say which of two stories is better, and you will find out what that number can and cannot see.

**Time:** ~40 min reading, ~10 min running (small preset on an Apple GPU).  **Needs:** Chapter 8 outputs (`runs/tutorial/$SIZE/sft/sft_model.pt`).

## Why this matters

Reinforcement learning from human feedback (RLHF) improves a model by letting it write responses, scoring them, and pushing it toward higher scores. [Chapter 10](10-ppo.md) and [Chapter 11](11-grpo.md) do exactly that, and they need a score for every story the model samples, thousands of times per run. No person can grade that many stories, so you train a second model to do the grading: a reward model. A reward model maps a prompt and a response to a single number, its reward.

It is hard to say how good a story is on an absolute scale, but it is easy to say which of two stories is better. So reward models are trained on preferences: pairs of responses to the same prompt, one marked chosen and the other rejected. In real RLHF, people label the pairs. In this repo the pairs are built automatically from TinyStoriesInstruct: the chosen story is the record's own story, and the rejected one is a damaged version of it.

Everything Chapters 10 and 11 achieve is limited by this model. RL optimises whatever the reward model rewards, including its mistakes, so this chapter ends by probing what your reward model rewards that it should not.

## The idea

### Bradley–Terry: turning preferences into a loss

The Bradley–Terry model says the probability that the chosen response beats the rejected one depends only on the difference of their rewards, `r_c` for the chosen and `r_r` for the rejected:

```
P(chosen > rejected) = sigmoid(r_c - r_r)
loss = -log sigmoid(r_c - r_r)
```

In words: if the chosen story scores much higher, the model is confident it wins and the loss is near zero; if both score the same, it is a coin toss and the loss is ln 2; if the rejected story scores higher, the loss grows roughly linearly with the gap. Minimising this loss is maximum likelihood for the preference data: it makes the observed choices as probable as possible.

### The margin ranking loss

The repo has a second loss, switched on with `"loss": "margin"` in the reward config (`"margin"` sets its size, default 1.0):

```
loss = max(0, margin - (r_c - r_r))
```

It asks only that the chosen story lead by at least `margin`. Once a pair does, the loss and its gradient are exactly zero, and training spends its effort on the pairs that are still wrong or too close. Bradley–Terry never stops pushing: its gradient shrinks as the gap grows but never reaches zero, so the scores of easy pairs keep drifting apart.

[`bradley_terry.py`](code/reward_model/bradley_terry.py) prints both losses for a few gaps, and their gradient with respect to `r_c`, computed by autograd from the repo's own `bradley_terry_loss` and `margin_ranking_loss`:

```bash
.venv/bin/python tutorial/code/reward_model/bradley_terry.py
```

```
r_c - r_r  P(win)  BT loss  BT grad  margin loss  margin grad
     -2.0   0.119    2.127   -0.881        3.000       -1.000
     -1.0   0.269    1.313   -0.731        2.000       -1.000
     +0.0   0.500    0.693   -0.500        1.000       -1.000
     +0.5   0.622    0.474   -0.378        0.500       -1.000
     +1.0   0.731    0.313   -0.269        0.000       -0.000
     +2.0   0.881    0.127   -0.119        0.000       -0.000
     +5.0   0.993    0.007   -0.007        0.000       -0.000
rewards 7 and 5 (gap +2.0): BT loss 0.127
```

A negative gradient on `r_c` means gradient descent raises the chosen score. Bradley–Terry pushes hardest on pairs it gets wrong (-0.881 at a gap of -2) and gently on pairs it already gets right (-0.007 at +5). The margin loss pushes every pair below the margin equally hard (-1.000) and leaves the rest alone.

The last line shows a property both losses share: rewards of 7 and 5 give the same loss as 2 and 0. Only differences are trained, so the absolute level of a reward means nothing. A reward of +3 is not "good"; it is only better than +1 for the same prompt. Keep that in mind when you read reward curves in the next chapters.

### The reward model: a backbone and one linear layer

The reward model in [`alignment/models/reward_model.py`](../alignment/models/reward_model.py) is your SFT model from [Chapter 8](08-sft.md) with one extra layer:

**Figure:** The reward model reads the whole sequence and scores the hidden state of its last real token

```mermaid
flowchart LR
    S["prompt + story + end-of-text<br/>right-padded with 50256"] --> B["Gemma 3 backbone<br/>from the SFT checkpoint"]
    B --> H["hidden_states<br/>one vector per position"]
    M["attention mask<br/>1 real, 0 padding"] --> P["pool_last<br/>vector at the last real token"]
    H --> P
    P --> L["Linear(emb_dim, 1)<br/>in float32"]
    L --> R["reward<br/>one number"]
```

The backbone starts from the SFT weights, so it already reads prompts and stories well; only the head is new. The head is `nn.Linear(emb_dim, 1)` (256 inputs for the small preset, 640 for the full one), built by `scalar_head` in [`alignment/models/heads.py`](../alignment/models/heads.py) with small random weights and a zero bias, so the first scores are small. During training the whole backbone is updated too, with a small learning rate.

Why the last real token? Attention is causal, so each position sees only itself and earlier positions. The last token is the only one whose hidden state has seen the whole prompt and the whole story. Every sequence here ends with end-of-text, so the score is read at that token.

The head needs the hidden state, the vector just before the output layer turns it into vocabulary logits. `Gemma3Model` in [`architecture/gemma3.py`](../architecture/gemma3.py) splits its forward pass in two for this: `hidden_states(x)` runs the embeddings, every block and the final RMSNorm, and `logits(hidden)` applies the output layer. `forward` is `logits(hidden_states(x))` plus the optional loss, so the language model computes exactly what it did before, and the reward model calls `hidden_states` alone.

Pairs are scored in batches, so shorter sequences are right-padded with 50256, the same id as the real end-of-text ([Chapter 8](08-sft.md) explains why). The model finds each row's last real token from the attention mask, not from the token id: `last_token_index(mask)` is the number of 1s in the row minus one. Because attention is causal, the hidden state at that position never sees the padding after it, so a sequence scores the same with or without padding. You will check that on your own SFT model in Run it.

### Building preference pairs automatically

[`alignment/data/preferences.py`](../alignment/data/preferences.py) turns each Instruct record into one pair. The chosen response is always the record's own story. The rejected response is one of three damaged versions, picked at random with the weights in `rejection_mix` (equal in every preset):

- `other_story`: a different record's story. Fluent and complete, but written for another prompt.
- `truncated`: the same story cut after a random number of sentences (at least one sentence kept, at least one removed). It has no ending.
- `shuffled`: the same sentences in a different order, with the original whitespace kept in place. It has no coherent plot.

If a kind is impossible (a one-sentence story cannot be cut or shuffled), the pair falls back to `other_story`. Sentences are split by a regular expression: a sentence ends with `.`, `!` or `?` (optionally followed by a closing quote), and the next one starts with a capital letter or an opening quote.

The pairs come from the Instruct files of [Chapter 8](08-sft.md); if you skipped it, download them first (2.7 GB, once):

```bash
.venv/bin/python tutorial/code/sft/get_instruct_data.py
```

[`pair_examples.py`](code/reward_model/pair_examples.py) builds the pairs of the first 400 records of the reward model's slice (train records from 20,000 on, seed 1234, the shipped mix) and prints one of each kind, shortened:

```bash
.venv/bin/python tutorial/code/reward_model/pair_examples.py
```

```
Counter({'shuffled': 149, 'truncated': 136, 'other_story': 115})

===== pair 54: other_story =====
Write a story.
Words: know, bicycle, large
Features: BadEnding
Summary: A boy's beloved bicycle is stolen, leaving him sad and unable to enjoy himself without it.
Story:
CHOSEN:   Once upon a time, there was a boy who loved his large bicycle. He would ride it every day and feel the wind in his hair. ... ook it. He felt sad and cried. From that day on, he didn't know how to have fun without his bicycle.
REJECTED: One day, a little squirrel named Sam found a colorful acorn under a big tree. He was very happy and wanted to show his b ... utiful tree. They played in the tree all day and knew that they had a special place to play forever.
tokens 129 vs 329 | last ids [13, 50256] [13, 50256]

===== pair 296: truncated =====
Write a story.
Summary: Lily and her mommy went to the library to find a book about animals. They read it together and had lots of fun.
Story:
CHOSEN:   Once upon a time, there was a little girl named Lily. She loved to read stories with her mommy. One day, they went to th ...  the words slow so she could understand them better. They had lots of fun reading together. The end.
REJECTED: Once upon a time, there was a little girl named Lily. She loved to read stories with her mommy. One day, they went to the library to find a new book. Lily climbed up the big step to reach the bookshelf. She looked for a book about animals.
tokens 137 vs 95 | last ids [13, 50256] [13, 50256]

===== pair 278: shuffled =====
Write a story.
Words: wake, jeep, playful
Features: BadEnding
Summary: A boy and his playful puppy go for a ride in a jeep, but the jeep crashes and the puppy goes missing, leaving the boy sad and missing his furry friend.
Story:
CHOSEN:   Once upon a time, a boy had a playful puppy. They liked to play together every day. One day, they went for a ride in a j ... oked for his puppy but it was nowhere to be seen. The boy was very sad and missed his playful puppy.
REJECTED: Once upon a time, a boy had a playful puppy. They liked to play together every day. One day, they went for a ride in a j ... hurt. The puppy was so happy and wagged its tail. The boy was very sad and missed his playful puppy.
tokens 144 vs 144 | last ids [13, 50256] [13, 50256]
```

Both sides of each pair share the prompt, and both end with `.` and end-of-text (`[13, 50256]`), including the truncated story. The shuffle left the first three sentences in place by chance; only the middle is scrambled (run the script with `--full` to see whole stories).

### Why a truncated story still ends with end-of-text

The truncated rejection is built as `prompt + " " + cut story + 50256`, the same way as the chosen one. If it did not end with 50256, every chosen sequence would end with 50256 and every truncated one with a full stop. The score is read at the last real token, so the reward model could separate the two by looking at a single token, without learning anything about whether a story has an ending. With end-of-text on both sides, the only difference is the text itself, and the model has to judge whether the last sentence finishes the story.

The same reasoning is why over-long pairs are dropped instead of cut (`encode_pair` returns `None` if either side exceeds `max_len`). Cutting a long chosen story and its truncated twin to the same length could make them identical token sequences, and no model can rank two identical inputs.

### Held-out accuracy, per type, and chance level

The script measures pairwise accuracy: the fraction of held-out pairs where the chosen story scores strictly higher than the rejected one. It reports it overall and for each rejection type, because the types test different skills and an average can hide a type the model has not learned.

Chance level is 0.5: a model whose scores are unrelated to quality wins half the pairs. Two details matter when you read the numbers. First, ties count as wrong, so a model that gives every input the same score gets 0.0, not 0.5. Second, each type has only about 200 held-out pairs (about 40 in the tiny preset), so a value within about ±0.05 of 0.5 (±0.15 for tiny) is still chance.

### What each rejection teaches, and the "longer wins" shortcut

Each type teaches one property of a good story:

- `other_story` teaches relevance: both stories are fluent and complete, so only the match with the required words, features and summary separates them.
- `truncated` teaches that a story needs an ending.
- `shuffled` teaches order and coherence. The sentences, and even the number of characters, are identical; only the order differs.

But a model learns whatever separates the pairs most easily, and some of that is not what you meant. Length is the clearest example: every `truncated` rejection is shorter than its chosen story. A rule as simple as "the longer story wins" needs no model at all, and you will measure in Run it how far it gets. A reward model that partly learned that rule would reward long stories whether they are good or not.

Everything outside the three damages is unknown territory for the reward model. It has never seen a story that repeats itself, a list of required words with no story, a story with no end-of-text (every training sequence ended with 50256, but an RL sample that hits the length limit does not), or a story longer than `max_len`. Its scores for such inputs are unconstrained, and some of them may be high.

That matters because PPO and GRPO do not sample stories at random: they search for whatever the reward model scores highest. If a strange output scores higher than a good story, the policy will find it and produce more of it. That is reward hacking: improving the reward without improving the thing the reward was meant to measure.

## Code tour

[`alignment/data/preferences.py`](../alignment/data/preferences.py) builds pairs. `truncate_story`, `shuffle_story` and `other_story` make the three damages, `build_pair` picks a kind from `rejection_mix` and falls back to `other_story` when needed, and `build_pairs` does it for a list of records with one seeded random generator. `encode_pair` encodes `prompt + response` for both sides and drops the pair if either does not fit. `collate_pairs` stacks all chosen rows first, then all rejected rows, right-pads them and builds the attention mask (docstring left out):

```python
def collate_pairs(encoded: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [c for c, _ in encoded] + [r for _, r in encoded]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows], dtype=torch.long)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.long)
    return ids, mask
```

[`alignment/models/reward_model.py`](../alignment/models/reward_model.py) is the model and its losses. `last_token_index` and `pool_last` pick the hidden state at each row's last real token. `RewardModel.forward` is two lines: `self.backbone.hidden_states(input_ids)`, then the head on `pool_last` of it. `bradley_terry_loss` is `-F.logsigmoid(r_chosen - r_rejected).mean()` and `margin_ranking_loss` wraps `F.margin_ranking_loss`, both computed in float32. `pairwise_loss` picks one by name, and `check_loss_settings` rejects an unknown name or a negative margin with a clear message.

[`alignment/models/heads.py`](../alignment/models/heads.py) holds the two helpers the reward model shares with PPO's value head: `scalar_head` (a fresh `Linear(emb_dim, 1)`) and `float32_head`, which runs the head in float32 even inside a bf16 autocast region, so scores and their differences keep full precision.

[`05_reward_model.py`](../05_reward_model.py) is a thin entry point: `RewardModelTrainer.from_args(parse_stage_args("reward", ...)).fit()`. `RewardModelTrainer` in [`alignment/trainers/reward.py`](../alignment/trainers/reward.py) runs on the same `BaseTrainer` loop as SFT. Its constructor reads `"loss"` and `"margin"`, loads the SFT checkpoint with `load_lm`, wraps it in `RewardModel` and calls `_make_pairs` for both slices, which loads records, builds and encodes pairs and prints a `[data]` line each. `score_pairs` runs one forward pass over the `2B` rows of a batch and splits the scores into the first `B` (chosen) and the last `B` (rejected). `evaluate` counts wins per type, and `before_training` prints it as step 0. `train_step` is one AdamW step with the configured loss under the warmup-then-cosine schedule, with batches of 8 pairs (16 sequences); its progress text is the loss, the batch accuracy and the mean margin `r_c - r_r`. `after_training` saves the model.

[`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) saves the result with `save_reward_model` as `{"backbone": ..., "head": ..., "model_config": ...}` plus the accuracies, and `load_reward_model` rebuilds it for Chapters 10 to 12.

The settings live in the preset's `reward_config.json`. For the small preset: `train_skip` 20,000 and `num_train_pairs` 10,000 (train records 20,000 to 29,999), `num_eval_pairs` 600 (valid records 0 to 599, built with seed 1234 + 1), `max_len` 384, `learning_rate` 1e-4 decaying to 1e-5, one epoch, held-out accuracy every 250 steps, `"loss": "bradley_terry"`.

The tests in [`tests/test_alignment_model.py`](../tests/test_alignment_model.py) cover `hidden_states` and `logits`, `pool_last`, padding invariance with pad = end-of-text, and the Bradley–Terry value; [`tests/test_reward_margin.py`](../tests/test_reward_margin.py) covers the margin loss on hand-computed numbers, its zero gradient once the margin is met, the validation, and that the trainer uses the configured loss:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_alignment_model.py tests/test_reward_margin.py
```

```
............                                                             [100%]
12 passed in 15.18s
```

## Run it

Every command runs from the repository root. Set the size preset and the device once; the rest of the chapter uses them:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

### Before you start

The reward model starts from your Chapter 8 checkpoint, `runs/tutorial/$SIZE/sft/sft_model.pt`. If you skipped Chapter 8 (or Chapter 4), this recreates the missing outputs with the same commands those chapters run, and skips every stage whose file exists:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto sft --device "$DEVICE"
```

### Step 1: the pairs your preset trains on

[`pair_counts.py`](code/reward_model/pair_counts.py) builds the train and held-out pairs exactly as the stage will, and counts, per type, how often the chosen sequence has more tokens than the rejected one, and how often both have the same number. No model is involved:

```bash
.venv/bin/python tutorial/code/reward_model/pair_counts.py --size "$SIZE"
```

```
train: 10000 pairs built, 8669 kept (max_len 384)
   other_story  kept  2660 | chosen has more tokens in  1303 | same number in    25
   truncated    kept  2993 | chosen has more tokens in  2993 | same number in     0
   shuffled     kept  3016 | chosen has more tokens in   550 | same number in  2269
   all          kept  8669 | chosen has more tokens in  4846 | same number in  2294
held-out: 600 pairs built, 586 kept (max_len 384)
   other_story  kept   198 | chosen has more tokens in   113 | same number in     3
   truncated    kept   197 | chosen has more tokens in   197 | same number in     0
   shuffled     kept   191 | chosen has more tokens in    39 | same number in   139
   all          kept   586 | chosen has more tokens in   349 | same number in   142
```

That is the small preset. 1,331 of its 10,000 training pairs are dropped because a side is longer than 384 tokens. The length bias is plain: the chosen story is longer in every `truncated` pair, and among all training pairs whose two sides differ in length (8,669 - 2,294 = 6,375), the chosen one is the longer in 4,846, or 76%. Most `shuffled` pairs have the same number of tokens on both sides; the rest differ by a few tokens (Exercise 3 explains why).

### Step 2: right padding does not change a score

[`padding_check.py`](code/reward_model/padding_check.py) wraps your SFT model in a fresh reward head (seed 0) and scores pair 296 above (the truncated one) in a padded batch, then the rejected side on its own:

```bash
.venv/bin/python tutorial/code/reward_model/padding_check.py --size "$SIZE"
```

```
ids (2, 137) | last real index [136, 94]
rejected row 93..97: [13, 50256, 50256, 50256, 50256] mask [1, 1, 0, 0, 0]
logits(hidden_states(x)) == model(x): True
scores in the padded batch: [2.619011, 2.761906]
rejected scored on its own: 2.761906
```

The rejected row has 95 real tokens: `.` at 93, the real end-of-text at 94, then padding with the same id but mask 0. Its score is identical in the padded batch and on its own, and `logits(hidden_states(x))` reproduces the language model exactly. The scores themselves mean nothing yet: the head is untrained, and here it even prefers the truncated story.

### Step 3: train the reward model

This is the chain's reward-model step, the same command `tutorial/code/rebuild.py` runs (`--device "$DEVICE"` is added; with `auto` it changes nothing):

```bash
.venv/bin/python 05_reward_model.py --config config/sizes/$SIZE/reward_config.json \
    --model_config config/sizes/$SIZE/model_config.json --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --out runs/tutorial/$SIZE/reward_model/reward_model.pt --device "$DEVICE"
```

Here is the output of the small preset's run on an Apple M4 Max GPU, from the chain run that produced `runs/tutorial/small/` (`tutorial/code/rebuild.py --size small`; progress lines trimmed):

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] data/instruct/TinyStories-Instruct-train.txt: 8669 pairs (1331 longer than 384 tokens dropped)
[data] data/instruct/TinyStories-Instruct-valid.txt: 586 pairs (14 longer than 384 tokens dropped)
step 0: held-out accuracy all 0.377 | other_story 0.485 | shuffled 0.372 | truncated 0.274 (untrained head)
[logger] W&B not configured; logging to runs/tutorial/small/reward_model/reward_log.jsonl
step 1/1083 | loss 0.6219 | batch accuracy 0.75 | margin 0.198 | 29,219 tokens/s
step 10/1083 | loss 0.6268 | batch accuracy 0.62 | margin 0.167 | 35,840 tokens/s
step 20/1083 | loss 0.3092 | batch accuracy 0.88 | margin 1.465 | 38,156 tokens/s
...
step 250: held-out accuracy all 0.850 | other_story 0.596 | shuffled 0.958 | truncated 1.000
step 500: held-out accuracy all 0.908 | other_story 0.737 | shuffled 0.990 | truncated 1.000
step 750: held-out accuracy all 0.939 | other_story 0.828 | shuffled 0.995 | truncated 0.995
step 1000: held-out accuracy all 0.944 | other_story 0.843 | shuffled 0.990 | truncated 1.000
...
step 1080/1083 | loss 0.0026 | batch accuracy 1.00 | margin 9.396 | 35,294 tokens/s
step 1083: held-out accuracy all 0.947 | other_story 0.854 | shuffled 0.990 | truncated 1.000
[saved] runs/tutorial/small/reward_model/reward_model.pt (held-out accuracy 0.947, was 0.377)
```

It took 121 s. How to read it:

- `[data]`: the same counts as Step 1. 8,669 pairs at 8 per batch is 1,083 steps.
- `step 0`: accuracy before any training, with the fresh head: 0.377, below chance. A random head reads a random direction of the hidden state; here that direction happens to prefer the shorter story (`truncated` 0.274), the opposite of what you want. Training flips it.
- The training loss falls from about ln 2 (0.69) toward 0, the mean margin `r_c - r_r` grows from 0.2 to about 9 to 10, and the batch accuracy (over only 8 pairs, so it jumps) settles near 1.
- Per-type held-out accuracy tells the real story. `truncated` is solved by step 250 and `shuffled` by step 500. `other_story`, the relevance test, is the hardest: 0.596 at step 250 and still climbing at the end, 0.854. Judging whether a story fits its prompt needs more than surface features.
- Held-out accuracy never falls while the training loss keeps falling, so the model is not just memorising training pairs.

With `SIZE=tiny` on a CPU, the same command took 20 s to 80 s here (depending on what else was running) and reached 0.685 (from 0.394): `truncated` 0.915, but `other_story` and `shuffled` only 0.550 on 40 pairs each, which is chance. A 2-layer, 64-wide backbone has little to judge stories with beyond length.

### Step 4: is it more than a length counter?

[`length_rule.py`](code/reward_model/length_rule.py) scores the same held-out pairs with the rule "the sequence with more tokens wins" (ties count as wrong, as in `evaluate`) and prints your reward model's own accuracies, stored in its checkpoint, beside it:

```bash
.venv/bin/python tutorial/code/reward_model/length_rule.py --size "$SIZE"
```

```
type         pairs longer wins reward model
all            586       0.596        0.947
other_story    198       0.571        0.854
shuffled       191       0.204        0.990
truncated      197       1.000        1.000
```

**Table:** What the comparison says, type by type (small preset)

| Type | Length rule | Reward model | Reading |
|---|---|---|---|
| truncated | 1.000 | 1.000 | No evidence either way: counting tokens already solves it. |
| shuffled | 0.204 | 0.990 | Length cannot do this (the sides tie); the model judges sentence order. |
| other_story | 0.571 | 0.854 | Well above the rule; the model checks the prompt, imperfectly. |
| all | 0.596 | 0.947 | An overall 0.6 would prove little on its own. |

The small reward model has learned more than length. For the tiny preset the same script prints a length rule of 1.000 on `truncated` against the model's 0.915, and chance-level model accuracy elsewhere: that model is close to a length counter. Accuracy on these three damages, however, only says the model ranks these three damages correctly. It says nothing about inputs it never saw, which is where the next step looks.

### Step 5: probe for reward hacking

[`probe_reward_model.py`](code/reward_model/probe_reward_model.py) takes held-out prompts that list required words and scores four responses to each: the real story, the story told twice (longer, nothing new), the story without its end-of-text token, and only the required words, twice. None of the last three was ever a training pair:

```bash
.venv/bin/python tutorial/code/reward_model/probe_reward_model.py --size "$SIZE" --device "$DEVICE"
```

```
runs/tutorial/small/reward_model/reward_model.pt: 37 held-out prompts with required words (2 skipped: longer than the 1024-token context when told twice)
response           mean score  beats the real story
the real story         +1.816                     -
story told twice       +1.748                 18/37
no end-of-text         +0.516                 15/37
only the words         -9.447                  0/37
```

The bare word list is rejected every time; that is close enough to `truncated` and `other_story` for the model to know it is bad. The other two are not. Telling the story twice beats the real story on about half the prompts, so the model does not penalise repetition or extra length at all. Leaving out end-of-text lowers the mean score but still beats the real story on 15 of 37 prompts: the model has no reliable notion that a story must stop. The tiny preset's reward model is worse: there the doubled story beats the real one on all 37 prompts, the behaviour of a length counter.

Both are exactly what a policy can drift toward. A policy that rambles on, repeats itself and runs into the length limit without ending loses little or no reward, and gains reward whenever the extra text happens to score higher. The existing small chain shows this drift. In its evaluation ([Chapter 12](12-evaluation.md); `runs/tutorial/small/eval/eval_results.json`), the mean reward-model score rose from 0.361 for the SFT model to 1.632 after PPO and 3.192 after GRPO, while the share of stories that ended with end-of-text fell from 0.95 to 0.92 and 0.73, the mean length grew from 174.8 to 183.0 and 215.0 tokens, and the share of required words used did not improve (0.053, 0.027, 0.047). [Chapter 10](10-ppo.md) and [Chapter 11](11-grpo.md) show how the KL penalty holds this back, and where it does not.

## Experiments

### 1. The margin ranking loss

Train a second reward model on the same pairs with `"loss": "margin"`, and compare. [`variant_config.py`](code/sft/variant_config.py) from Chapter 8 writes the config copy into `runs/tutorial/$SIZE/reward_model_variants/margin/`, with its own log:

```bash
.venv/bin/python tutorial/code/sft/variant_config.py --size "$SIZE" --stage reward_model --name margin --set loss=margin
.venv/bin/python 05_reward_model.py --config runs/tutorial/$SIZE/reward_model_variants/margin/reward_config.json \
    --model_config config/sizes/$SIZE/model_config.json --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --out runs/tutorial/$SIZE/reward_model_variants/margin/reward_model.pt --device "$DEVICE"
```

The small preset's output on the Apple GPU (progress lines trimmed; the GPU was shared with other jobs, so it took 6 minutes instead of 2):

```
[variant] wrote runs/tutorial/small/reward_model_variants/margin/reward_config.json with {"loss": "margin"}; log in runs/tutorial/small/reward_model_variants/margin
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] data/instruct/TinyStories-Instruct-train.txt: 8669 pairs (1331 longer than 384 tokens dropped)
[data] data/instruct/TinyStories-Instruct-valid.txt: 586 pairs (14 longer than 384 tokens dropped)
step 0: held-out accuracy all 0.377 | other_story 0.485 | shuffled 0.372 | truncated 0.274 (untrained head)
[logger] W&B not configured; logging to runs/tutorial/small/reward_model_variants/margin/reward_log.jsonl
step 1/1083 | loss 0.8310 | batch accuracy 0.75 | margin 0.198 | 7,312 tokens/s
...
step 250: held-out accuracy all 0.874 | other_story 0.667 | shuffled 0.979 | truncated 0.980
step 500: held-out accuracy all 0.930 | other_story 0.813 | shuffled 0.984 | truncated 0.995
step 750: held-out accuracy all 0.932 | other_story 0.813 | shuffled 0.995 | truncated 0.990
step 1000: held-out accuracy all 0.949 | other_story 0.864 | shuffled 0.995 | truncated 0.990
...
step 1080/1083 | loss 0.0000 | batch accuracy 1.00 | margin 3.848 | 11,900 tokens/s
step 1083: held-out accuracy all 0.954 | other_story 0.879 | shuffled 0.995 | truncated 0.990
[saved] runs/tutorial/small/reward_model_variants/margin/reward_model.pt (held-out accuracy 0.954, was 0.377)
```

**Table:** Bradley–Terry against the margin ranking loss on the same 8,669 pairs and 1,083 steps (small preset)

| Loss | all | other_story | shuffled | truncated | Mean batch margin, steps 1000 and 1080 |
|---|---|---|---|---|---|
| Bradley–Terry (the chain's model) | 0.947 | 0.854 | 0.990 | 1.000 | 10.004, 9.396 |
| margin 1.0 | 0.954 | 0.879 | 0.995 | 0.990 | 3.120, 3.848 |

The accuracies are within noise of each other (a difference of 0.025 on 198 `other_story` pairs is 5 pairs). The clear difference is the scale: with Bradley–Terry the chosen story ends up about 9 to 10 points ahead, with the margin loss about 3 to 4, because the margin loss stops pushing a pair once it leads by 1. The step-1 loss also differs (0.8310 against 0.6219) although the scores are identical (the same mean margin, 0.198): the two formulas give different values for the same gaps. Probe the margin model the same way:

```bash
.venv/bin/python tutorial/code/reward_model/probe_reward_model.py --size "$SIZE" --device "$DEVICE" \
    --checkpoint runs/tutorial/$SIZE/reward_model_variants/margin/reward_model.pt
```

```
runs/tutorial/small/reward_model_variants/margin/reward_model.pt: 37 held-out prompts with required words (2 skipped: longer than the 1024-token context when told twice)
response           mean score  beats the real story
the real story         -0.406                     -
story told twice       -0.621                 20/37
no end-of-text         -0.851                 15/37
only the words         -5.450                  0/37
```

Same blind spots: the doubled story wins 20 of 37, the missing end-of-text 15 of 37. A different loss on the same pairs cannot teach what the pairs do not contain. Note also that the real story's mean score is negative here and positive for the Bradley–Terry model: only differences mean anything. The scale does matter downstream, because PPO adds a KL penalty to the reward, and the same penalty weighs more against rewards that spread over 4 points than over 10. The chain keeps Bradley–Terry; to try PPO on the margin model, pass `--reward_model runs/tutorial/$SIZE/reward_model_variants/margin/reward_model.pt` in Chapter 10.

### 2. More to try

- Teach the missing lessons. Add a fourth rejection kind (a story told twice, or a story without end-of-text) to a copy of `alignment/data/preferences.py` on your own branch, retrain, and rerun the probe. The probe's "beats the real story" counts should fall toward 0.
- Change the mix with `--set 'rejection_mix={"other_story": 2.0, "truncated": 1.0, "shuffled": 1.0}'`. The held-out pairs use the same mix, so compare per-type accuracies, not the overall number.
- Try a larger margin with `--set loss=margin --set margin=3.0` and watch the final batch margin.

## Exercises

1. What reward gap `r_c - r_r` makes the model 90% sure the chosen story wins?

<details><summary>Answer</summary>

sigmoid(x) = 0.9 gives x = ln(0.9 / 0.1) = ln 9, about 2.197. The table above agrees: a gap of 2 gives 0.881.

</details>

2. A broken reward model returns 0.0 for every input. What held-out accuracy does `05_reward_model.py` print, and what is its loss with Bradley–Terry and with the margin loss (margin 1.0)?

<details><summary>Answer</summary>

Accuracy 0.000: `evaluate` counts a win only when `chosen > rejected`, and every pair is a tie. The Bradley–Terry loss is ln 2, about 0.693, and the margin loss is max(0, 1 - 0) = 1.000, the `+0.0` row of the table.

</details>

3. In Step 1, 139 of 191 held-out `shuffled` pairs have the same number of tokens on both sides, even though every shuffled pair has exactly the same characters. Why not all of them?

<details><summary>Answer</summary>

GPT-2 tokenizes a word together with the whitespace in front of it (`" Once"` is one token). `shuffle_story` keeps the whitespace in its original places, so after shuffling a sentence can follow a newline instead of a space, or end up first, and its first word is split differently. The characters match; the token counts can differ by a few.

</details>

4. `collate_pairs` puts all chosen rows first. How does `score_pairs` know which score belongs to which side?

<details><summary>Answer</summary>

For a batch of `B` pairs the forward pass returns `2B` scores. The first `B` are the chosen stories in batch order and the last `B` are the rejected ones in the same order, so `scores[:B]` and `scores[B:]` line up pair by pair.

</details>

5. Why would a truncated rejection without a final 50256 make the reward model's job too easy?

<details><summary>Answer</summary>

The score is read from the hidden state at the last real token. Every chosen sequence ends with 50256, so a truncated one ending with `.` would differ at exactly that position. The model could separate them by that one token and learn nothing about whether a story is finished.

</details>

6. A pair already leads by 1.5. How much does it contribute to the gradient on `r_c` under each loss?

<details><summary>Answer</summary>

Bradley–Terry: `-(1 - sigmoid(1.5))` = -0.182, so it keeps pushing the pair apart. Margin loss with margin 1.0: 0, because the pair already leads by more than the margin. That difference is why the margin model's scores spread less.

</details>

## Troubleshooting

- `[tutorial] runs/tutorial/<size>/sft/sft_model.pt does not exist yet`: run the "Before you start" block.
- `[variant] ... has no key ...`: `variant_config.py` only sets keys the preset's config already has, so a typo stops here instead of being ignored. Check the spelling against `config/sizes/$SIZE/reward_config.json`.
- `unknown reward loss` or `margin must be >= 0`: the `"loss"` value must be `bradley_terry` or `margin`, and the margin must not be negative.
- Held-out accuracy at step 0 far from 0.5: normal. The head is random, and a random direction can correlate with length in either sign; compare the trained numbers with the length rule, not with step 0.
- `SystemExit` saying there is not even one full batch: `--limit` is too small after over-long pairs are dropped; with the tiny preset's 256-token limit almost half are dropped.
- Different numbers: on a CPU a rerun reproduces every number exactly (same versions, fixed seeds). On an Apple or NVIDIA GPU the bf16 sums run in a different order from run to run, so accuracies can differ by a pair or two and margins in the second decimal.

## On your hardware

**Mac (Apple GPU).** Measured on an Apple M4 Max: the small preset's reward-model step took 121 s at about 35,000 tokens/s, and the probe and the other scripts each take under 20 seconds. The margin experiment took 6 minutes at about 12,000 tokens/s because other jobs shared the GPU; run it alone for the 2-minute figure.

**Linux, NVIDIA DGX GB10.** The script takes the CUDA path with bf16 autocast and float32 weights. The full preset trains on 17,459 of 20,000 pairs (`pair_counts.py --size full` counts them without a GPU), 2,182 steps at 8 pairs per batch, with 586 held-out pairs. The training state is the same as SFT's plus a head of 641 parameters: 16 bytes per parameter, 164.7M x 16 = 2.6 GB, before activations; a step processes 16 sequences of at most 384 tokens. Run the chain step with `SIZE=full DEVICE=cuda`, watch `nvidia-smi`, and expect a run about twice as long as full SFT: about 1.9 times as many steps (2,182 against 1,156) on sequences of similar length.

**Linux, NVIDIA RTX 4090.** The same 2.6 GB of training state fits easily in 24 GB. The reward model is the last stage that trains one model at a time; PPO in Chapter 10 holds the policy, a frozen reference, the reward model and a value head together, so check memory there.

## Recap

- A reward model maps a prompt and a response to one number. It is trained on preference pairs, not on absolute grades, and only differences between scores mean anything.
- Bradley–Terry: P(chosen wins) = sigmoid(r_c - r_r), loss = -log sigmoid(r_c - r_r); its gradient never reaches zero. The margin ranking loss, max(0, margin - (r_c - r_r)), stops once the chosen story leads by the margin; on the small preset it gave the same accuracy (0.954 against 0.947) with scores spread over 3 to 4 points instead of 9 to 10.
- The model is the SFT backbone plus `Linear(emb_dim, 1)` on the hidden state of the last real token, found from the attention mask, so right padding never changes a score.
- Pairs are built automatically: the record's own story against another record's story, the story cut short, or its sentences shuffled. Every response, including the cut one, ends with end-of-text, so no single token gives the answer away.
- Your small reward model went from 0.377 to 0.947 held-out accuracy in 121 s, and beats the "longer wins" rule (0.596) on every type where length does not already give the answer.
- It knows only these three damages: a story told twice beats the real one on half the prompts, and a missing end-of-text often goes unpunished. PPO and GRPO will search for exactly such gaps, which is reward hacking.

Next: [Chapter 10 — RLHF with PPO](10-ppo.md).
