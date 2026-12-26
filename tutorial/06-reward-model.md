# Chapter 6 — The reward model

> You will build a model that reads a prompt and a story and returns one number for how good the story is, trained only on pairs that say which of two stories is better.

**Time:** ~30 min reading, ~2 min running.  **Prerequisite:** [Chapter 5](05-sft.md).

## Why this matters

Reinforcement learning from human feedback (RLHF) improves a model by letting it write responses, scoring them, and pushing it toward higher scores. Chapters 7 and 8 do exactly that, and they need a score for every story the model samples, thousands of times per run. No person can grade that many stories, so you train a second model to do the grading: a reward model. A reward model maps a prompt and a response to a single number, its reward.

It is hard to say how good a story is on an absolute scale, but it is easy to say which of two stories is better. So reward models are trained on preferences: pairs of responses to the same prompt, one marked chosen and the other rejected. In real RLHF, people label the pairs. In this repo the pairs are built automatically from TinyStoriesInstruct: the chosen story is the record's own story, and the rejected one is a damaged version of it.

Everything Chapters 7 and 8 achieve is limited by this model. RL optimises whatever the reward model rewards, including its mistakes, so you need to understand what it learns and what it does not.

## The idea

### Bradley–Terry: turning preferences into a loss

The Bradley–Terry model says the probability that the chosen response beats the rejected one depends only on the difference of their rewards:

```
P(chosen > rejected) = sigmoid(r_c - r_r)
loss = -log sigmoid(r_c - r_r)
```

In words: if the chosen story scores much higher, the model is confident it wins and the loss is near zero; if both score the same, it is a coin toss and the loss is ln 2; if the rejected story scores higher, the loss grows roughly linearly with the gap. Here are real values from the repo's `bradley_terry_loss`:

```bash
.venv/bin/python - <<'EOF'
import torch
from alignment.models.reward_model import bradley_terry_loss

for gap in (-2.0, -1.0, 0.0, 1.0, 2.0, 5.0):
    r_chosen, r_rejected = torch.tensor([gap]), torch.tensor([0.0])
    p = torch.sigmoid(r_chosen - r_rejected).item()
    loss = bradley_terry_loss(r_chosen, r_rejected).item()
    print(f"r_c - r_r = {gap:+.1f}   P(chosen wins) = {p:.3f}   loss = {loss:.3f}")
print(bradley_terry_loss(torch.tensor([7.0]), torch.tensor([5.0])).item())   # same gap, shifted
EOF
```

```
r_c - r_r = -2.0   P(chosen wins) = 0.119   loss = 2.127
r_c - r_r = -1.0   P(chosen wins) = 0.269   loss = 1.313
r_c - r_r = +0.0   P(chosen wins) = 0.500   loss = 0.693
r_c - r_r = +1.0   P(chosen wins) = 0.731   loss = 0.313
r_c - r_r = +2.0   P(chosen wins) = 0.881   loss = 0.127
r_c - r_r = +5.0   P(chosen wins) = 0.993   loss = 0.007
0.12692801654338837
```

The last line shows an important property: rewards of 7 and 5 give the same loss as 2 and 0. Only differences are trained, so the absolute level of a reward means nothing. A reward of +3 is not "good"; it is only better than +1 for the same prompt.

### The reward model: a backbone and one linear layer

The reward model in [`alignment/models/reward_model.py`](../alignment/models/reward_model.py) is the SFT model from Chapter 5 with one extra layer:

```
prompt + story + <|endoftext|>  ->  Gemma 3 backbone  ->  hidden state at the last real token  ->  Linear(emb_dim, 1)  ->  score
```

The backbone starts from the SFT weights, so it already reads prompts and stories well; only the head is new. The head is `nn.Linear(640, 1)` at full size, built by `scalar_head` in [`alignment/models/heads.py`](../alignment/models/heads.py) with small random weights (standard deviation `1/sqrt(emb_dim + 1)`) and a zero bias, so the first scores are small. During training the whole backbone is updated too, with a small learning rate (1e-5).

Why the last real token? Attention is causal, so each position sees only itself and earlier positions. The last token is the only one whose hidden state has seen the whole prompt and the whole story. Every sequence here ends with end-of-text, so the score is read at that token.

The head needs the hidden state, the vector just before the output layer turns it into vocabulary logits. `Gemma3Model` in [`architecture/gemma3.py`](../architecture/gemma3.py) splits its forward pass in two for this: `hidden_states(x)` runs the embeddings, every block and the final RMSNorm, and `logits(hidden)` applies the output layer. `forward` is `logits(hidden_states(x))` plus the optional loss, so the language model computes exactly what it did before, and the reward model calls `hidden_states` alone. A test checks that `model.logits(model.hidden_states(x))` equals `model(x)`; you will see it below too.

### Right padding does not change a score

Pairs are scored in batches, so shorter sequences are right-padded with 50256, the same id as the real end-of-text (Chapter 5 explains why). The model finds each row's last real token from the attention mask, not from the token id: `last_token_index(mask)` is the number of 1s in the row minus one. Because attention is causal, the hidden state at that position never sees the padding after it, so a sequence scores the same with or without padding. Here is a real pair, scored by the stand-in model from Chapter 5's run wrapped in a fresh reward head:

```bash
.venv/bin/python - <<'EOF'
import os, random, torch
from alignment.models.checkpoints import load_lm
from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import build_pairs, collate_pairs, encode_pair
from alignment.models.reward_model import RewardModel, last_token_index

torch.manual_seed(0)
lm, _, _ = load_lm(os.environ["RUNS"] + "/05-sft/sft_model.pt")    # the tiny stand-in after SFT
rm = RewardModel(lm).eval()
records = load_records("data/instruct/TinyStories-Instruct-train.txt", limit=400, skip=20000)
pair = build_pairs(records, random.Random(1234), {"other_story": 1.0, "truncated": 1.0, "shuffled": 1.0})[296]
chosen, rejected = encode_pair(get_tokenizer(), pair, max_len=256)
ids, mask = collate_pairs([(chosen, rejected)])
print("ids", tuple(ids.shape), "| last real index", last_token_index(mask).tolist())
print("rejected row 93..97:", ids[1, 93:98].tolist(), "mask", mask[1, 93:98].tolist())
with torch.no_grad():
    print("logits(hidden_states(x)) == model(x):", torch.equal(lm.logits(lm.hidden_states(ids)), lm(ids)[0]))
    print("scores in the padded batch:", [round(s, 6) for s in rm(ids, mask).tolist()])
    print("rejected scored on its own:", round(rm(torch.tensor([rejected]), torch.ones(1, len(rejected), dtype=torch.long)).item(), 6))
EOF
```

```
ids (2, 137) | last real index [136, 94]
rejected row 93..97: [13, 50256, 50256, 50256, 50256] mask [1, 1, 0, 0, 0]
logits(hidden_states(x)) == model(x): True
scores in the padded batch: [-0.399042, -0.226907]
rejected scored on its own: -0.226907
```

The rejected row has 95 real tokens: `.` at 93, the real end-of-text at 94, then padding with the same id but mask 0. Its score is identical in the padded batch and on its own. (`RUNS` is set in Run it below. The scores themselves mean nothing: a tiny untrained stand-in model, to show the pipeline runs.)

### Building preference pairs automatically

[`alignment/data/preferences.py`](../alignment/data/preferences.py) turns each Instruct record into one pair. The chosen response is always the record's own story. The rejected response is one of three damaged versions, picked at random with the weights in `rejection_mix` (equal by default):

- `other_story`: a different record's story. Fluent and complete, but written for another prompt.
- `truncated`: the same story cut after a random number of sentences (at least one sentence kept, at least one removed). It has no ending.
- `shuffled`: the same sentences in a different order, with the original whitespace kept in place. It has no coherent plot.

If a kind is impossible (a one-sentence story cannot be cut or shuffled), the pair falls back to `other_story`. Sentences are split by a regular expression: a sentence ends with `.`, `!` or `?` (optionally followed by a closing quote), and the next one starts with a capital letter or an opening quote.

Here are real pairs from the reward model's training slice (records from 20,000 onward, the same seed and mix as the script), shortened where long. An `other_story` pair:

```
Write a story.
Words: know, bicycle, large
Features: BadEnding
Summary: A boy's beloved bicycle is stolen, leaving him sad and unable to enjoy himself without it.
Story:

CHOSEN:   Once upon a time, there was a boy who loved his large bicycle. He would ride it every day and feel the wind in his hair. ... From that day on, he didn't know how to have fun without his bicycle.
REJECTED: One day, a little squirrel named Sam found a colorful acorn under a big tree. He was very happy and wanted to show his best friend, a bird named Lily. ... They played in the tree all day and knew that they had a special place to play forever.
```

A `truncated` pair (the prompt has only a summary):

```
Write a story.
Summary: Lily and her mommy went to the library to find a book about animals. They read it together and had lots of fun.
Story:

CHOSEN:   Once upon a time, there was a little girl named Lily. ... She looked for a book about animals. She found one and brought it to her mommy. They sat down and read it together. Lily read the words slow so she could understand them better. They had lots of fun reading together. The end.
REJECTED: Once upon a time, there was a little girl named Lily. She loved to read stories with her mommy. One day, they went to the library to find a new book. Lily climbed up the big step to reach the bookshelf. She looked for a book about animals.
```

A `shuffled` pair, in full:

```
Write a story.
Words: wake, jeep, playful
Features: BadEnding
Summary: A boy and his playful puppy go for a ride in a jeep, but the jeep crashes and the puppy goes missing, leaving the boy sad and missing his furry friend.
Story:

CHOSEN:   Once upon a time, a boy had a playful puppy. They liked to play together every day. One day, they went for a ride in a jeep. The puppy was so happy and wagged its tail. Then suddenly, the jeep crashed and the boy woke up hurt. He looked for his puppy but it was nowhere to be seen. The boy was very sad and missed his playful puppy.
REJECTED: Once upon a time, a boy had a playful puppy. They liked to play together every day. One day, they went for a ride in a jeep. He looked for his puppy but it was nowhere to be seen. Then suddenly, the jeep crashed and the boy woke up hurt. The puppy was so happy and wagged its tail. The boy was very sad and missed his playful puppy.
```

Note that the shuffle left the first three sentences in place by chance; only the middle is scrambled. The token view of the same three pairs:

```bash
.venv/bin/python - <<'EOF'
import random
from collections import Counter
from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import build_pairs, encode_pair

# The same records, seed and mix as 05_reward_model.py --limit 400
records = load_records("data/instruct/TinyStories-Instruct-train.txt", limit=400, skip=20000)
pairs = build_pairs(records, random.Random(1234), {"other_story": 1.0, "truncated": 1.0, "shuffled": 1.0})
print(Counter(p["kind"] for p in pairs))
enc = get_tokenizer()
for i in (54, 296, 278):
    chosen, rejected = encode_pair(enc, pairs[i], max_len=384)
    print(i, pairs[i]["kind"], "| tokens", len(chosen), "vs", len(rejected), "| last ids", chosen[-2:], rejected[-2:])
    print("   rejected ends:", repr(pairs[i]["rejected"][-45:]))
EOF
```

```
Counter({'shuffled': 149, 'truncated': 136, 'other_story': 115})
54 other_story | tokens 129 vs 329 | last ids [13, 50256] [13, 50256]
296 truncated | tokens 137 vs 95 | last ids [13, 50256] [13, 50256]
278 shuffled | tokens 144 vs 144 | last ids [13, 50256] [13, 50256]
```

(The `rejected ends:` lines are left out here; they show the last words of each rejected story above.) Both sides of each pair share the prompt, and both end with `.` and end-of-text (`[13, 50256]`), including the truncated story.

### Why a truncated story still ends with end-of-text

The truncated rejection is built as `prompt + " " + cut story + 50256`, the same way as the chosen one. If it did not end with 50256, every chosen sequence would end with 50256 and every truncated one with a period. The score is read at the last real token, so the reward model could separate the two by looking at a single token, without learning anything about whether a story has an ending. With end-of-text on both sides, the only difference is the text itself, and the model has to judge whether the last sentence finishes the story.

The same reasoning is why over-long pairs are dropped instead of cut (`encode_pair` returns `None` if either side exceeds `max_len`). Cutting a long chosen story and its truncated twin to the same length could make them identical token sequences, and no model can rank two identical inputs.

### Held-out accuracy, per type, and chance level

The script measures pairwise accuracy: the fraction of held-out pairs where the chosen story scores strictly higher than the rejected one. It reports it overall and for each rejection type, because the types test different skills and an average can hide a type the model has not learned.

Chance level is 0.5: a model whose scores are unrelated to quality wins half the pairs. Two details matter when you read the numbers. First, ties count as wrong, so a model that gives every input the same score gets 0.0, not 0.5. Second, each type has only about 200 held-out pairs in the full run (and about 100 to 140 in the stand-in run below), so a value within about ±0.05 of 0.5 is still chance.

### What each rejection teaches, and how a reward model can be fooled

Each type teaches one property of a good story:

- `other_story` teaches relevance: both stories are fluent and complete, so only the match with the required words, features and summary separates them.
- `truncated` teaches that a story needs an ending.
- `shuffled` teaches order and coherence. The sentences, and even the number of characters, are identical; only the order differs.

But the model learns whatever separates the pairs most easily, and some of that is not what you meant. Length is the clearest example. Over the 20,000 training pairs as built, the chosen story has more characters in all 6,638 `truncated` pairs, in 3,338 of 6,671 `other_story` pairs, and in none of the 6,691 `shuffled` pairs (same characters). So among the pairs whose lengths differ, the longer story is the chosen one 75% of the time. A rule as simple as "longer wins" scores well above chance (see Experiments). A reward model that partly learns that rule will reward long stories whether they are good or not.

Everything outside the three damages is unknown territory for the reward model. It has never seen a story that repeats itself, a list of required words with no story, a story with no end-of-text (every training sequence ended with 50256; an RL sample that hits the 256-token limit does not), or a story far longer than 384 tokens. Its scores for such inputs are unconstrained, and some of them may be high.

That matters because Chapters 7 and 8 do not sample stories at random: they search for whatever the reward model scores highest. If a strange output scores higher than a good story, the policy will find it and produce more of it. That is reward hacking: improving the reward without improving the thing the reward was meant to measure. Chapter 7 limits it with a KL penalty that keeps the policy close to the SFT model, and Chapter 9 checks the results with measures the reward model cannot fake: required-word coverage, end-of-text rate, length and diversity.

## Code tour

[`alignment/data/preferences.py`](../alignment/data/preferences.py) builds pairs. `_sentences_and_gaps` splits a story into sentences and the whitespace between them; `truncate_story`, `shuffle_story` and `other_story` make the three damages; `build_pair` picks a kind from `rejection_mix` and falls back to `other_story` when needed. `encode_pair` encodes `prompt + response` for both sides and drops the pair if either does not fit. `collate_pairs` stacks all chosen rows first, then all rejected rows, right-pads them and builds the attention mask (docstring left out):

```python
def collate_pairs(encoded: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [c for c, _ in encoded] + [r for _, r in encoded]
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows], dtype=torch.long)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.long)
    return ids, mask
```

[`alignment/models/reward_model.py`](../alignment/models/reward_model.py) is the model. `last_token_index` and `pool_last` pick the hidden state at each row's last real token. `RewardModel.forward` is two lines: `self.backbone.hidden_states(input_ids)`, then the head on `pool_last` of it. `bradley_terry_loss` is `-F.logsigmoid(r_chosen - r_rejected).mean()`, computed in float32.

[`alignment/models/heads.py`](../alignment/models/heads.py) holds the two helpers the reward model shares with PPO's value head: `scalar_head` (a fresh `Linear(emb_dim, 1)`) and `float32_head`, which runs the head in float32 even inside a bf16 autocast region, so scores and their differences keep full precision.

[`05_reward_model.py`](../05_reward_model.py) is a thin entry point: `RewardModelTrainer.from_args(parse_stage_args("reward", ...)).fit()`. `RewardModelTrainer` in [`alignment/trainers/reward.py`](../alignment/trainers/reward.py) runs on the same `BaseTrainer` loop as SFT (Chapter 5). Its constructor loads the SFT checkpoint with `load_lm`, wraps it in `RewardModel` and calls `_make_pairs` for both slices, which loads records, builds and encodes pairs and prints the `[data]` line. `score_pairs` runs one forward pass over the `2B` rows of a batch and splits the scores into the first `B` (chosen) and the last `B` (rejected). `evaluate` counts wins per type, and `before_training` prints it as step 0. `train_step` is one AdamW step under the same warmup-then-cosine schedule as SFT (`adamw_with_schedule`), with batches of 8 pairs (16 sequences); its progress text is the loss, the batch accuracy and the mean margin `r_c - r_r`. `after_training` saves the model.

[`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) saves the result with `save_reward_model` as `{"backbone": ..., "head": ..., "model_config": ...}` plus the accuracies, and `load_reward_model` rebuilds it for Chapters 7 to 9.

The settings live in [`config/reward_config.json`](../config/reward_config.json): `train_skip` 20,000 and `num_train_pairs` 20,000 (train records 20,000 to 39,999), `num_eval_pairs` 600 (valid records 0 to 599, built with seed 1235), `max_len` 384, `learning_rate` 1e-5 decaying to 1e-6, one epoch, accuracy every 500 steps.

The tests in [`tests/test_alignment_model.py`](../tests/test_alignment_model.py) cover `hidden_states` and `logits`, `pool_last`, padding invariance with pad = end-of-text, and the Bradley–Terry value; [`tests/test_alignment_data.py`](../tests/test_alignment_data.py) covers sentence splitting, the three damages and the fallback.

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_alignment_model.py -k "hidden_states or pool_last or reward or bradley"
```

```
....                                                                     [100%]
4 passed, 3 deselected in 2.07s
```

## Run it

As in Chapter 5, you run the stage on a tiny untrained stand-in model, to show the pipeline runs; its numbers mean nothing. The backbone is the stand-in after Chapter 5's 30-step SFT run. Accuracy near 0.5 is the expected result.

From the repo root:

```bash
export SCRATCH=/private/tmp/claude-501/s/223957603998/scratchpad
export RUNS=$SCRATCH/g3_tutorial_runs
.venv/bin/python -c "
import json, sys
cfg = json.load(open('config/reward_config.json'))
cfg['log_path'] = sys.argv[1] + '/reward_log.jsonl'
json.dump(cfg, open(sys.argv[1] + '/reward_config.json', 'w'), indent=2)
" $RUNS/06-reward-model
```

The config copy moves the log out of `data/models/`. Now train for 40 steps on at most 600 pairs:

```bash
.venv/bin/python 05_reward_model.py --config $RUNS/06-reward-model/reward_config.json --sft $RUNS/05-sft/sft_model.pt \
    --out $RUNS/06-reward-model/reward_model.pt --limit 600 --max_steps 40
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] data/instruct/TinyStories-Instruct-train.txt: 326 pairs (274 longer than 256 tokens dropped)
[data] data/instruct/TinyStories-Instruct-valid.txt: 380 pairs (220 longer than 256 tokens dropped)
step 0: held-out accuracy all 0.450 | other_story 0.423 | shuffled 0.447 | truncated 0.472 (untrained head)
[logger] W&B not configured; logging to /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/06-reward-model/reward_log.jsonl
step 1/40 | loss 0.7405 | batch accuracy 0.50 | margin -0.082 | 59,404 tokens/s
step 10/40 | loss 0.6945 | batch accuracy 0.38 | margin 0.004 | 91,444 tokens/s
step 20/40 | loss 0.6452 | batch accuracy 0.75 | margin 0.104 | 107,109 tokens/s
step 30/40 | loss 0.6818 | batch accuracy 0.75 | margin 0.027 | 115,611 tokens/s
step 40/40 | loss 0.7498 | batch accuracy 0.25 | margin -0.106 | 131,903 tokens/s
step 40: held-out accuracy all 0.453 | other_story 0.402 | shuffled 0.454 | truncated 0.486
[saved] /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/06-reward-model/reward_model.pt (held-out accuracy 0.453, was 0.450)
```

How to read it:

- `[data]`: the stand-in's 256-token context makes `max_len` 256, so almost half the pairs are dropped. With `--limit 600`, the train slice is capped at 600 records and the eval slice at its 600-record default.
- `step 0`: accuracy before any training, with the fresh head. It is the reference for "did training help?".
- `loss` hovers around 0.69 (ln 2) and the margin around 0: the scores barely separate chosen from rejected. `batch accuracy` jumps between 0.25 and 0.75 because a batch has only 8 pairs.
- Held-out accuracy stays at chance: 0.40 to 0.49 per type, on 97 `other_story`, 141 `shuffled` and 142 `truncated` pairs. A 64-wide, 2-layer model that cannot yet predict a single word has nothing to judge stories with.

The checkpoint at `$RUNS/06-reward-model/reward_model.pt` has the keys `backbone`, `head`, `model_config`, `accuracy`, `accuracy_before` and `steps`; for the stand-in the head's weight has shape `(1, 64)`.

### The full run on the DGX

After Chapter 5's full run has written `data/models/sft_model.pt`:

```bash
python 05_reward_model.py
```

That is the same as `python 05_reward_model.py --config config/reward_config.json --sft data/models/sft_model.pt --out data/models/reward_model.pt`. The pairs are deterministic, so the data lines will read `data/instruct/TinyStories-Instruct-train.txt: 17459 pairs (2541 longer than 384 tokens dropped)` and `data/instruct/TinyStories-Instruct-valid.txt: 586 pairs (14 longer than 384 tokens dropped)`. With 8 pairs per batch that is 2,182 steps, with held-out accuracy at steps 500, 1,000, 1,500, 2,000 and 2,182. The held-out set has 198 `other_story`, 191 `shuffled` and 197 `truncated` pairs.

What to watch, qualitatively:

- Step 0. The SFT backbone with a random head should be near chance. If one type is already far from 0.5 before training, the random head has happened to pick up some feature such as length.
- The training loss should fall below 0.69 and the margin should grow above 0.
- Per-type held-out accuracy. Each type should climb well above 0.5. A type that stays near 0.5 is a skill the reward model has not learned, and RL will not be pushed toward it. Compare the types with the length rule in Experiments: if `truncated` is near 1.0 but `shuffled` is near 0.5, the model may be judging length, not quality.
- Held-out accuracy should not fall while the training loss keeps falling; that would mean it memorises the training pairs.

The numbers come from your own run; this tutorial does not have them.

## Experiments

1. How far does "longer wins" get? This rule needs no model. It scores the full-size held-out pairs, with ties counted as wrong as in `evaluate`:

```bash
.venv/bin/python - <<'EOF'
import random
from collections import defaultdict
from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import build_pairs, encode_pair

# The held-out pairs of the full-size run: valid records 0-599, seed 1234 + 1, max_len 384
records = load_records("data/instruct/TinyStories-Instruct-valid.txt", limit=600)
pairs = build_pairs(records, random.Random(1235), {"other_story": 1.0, "truncated": 1.0, "shuffled": 1.0})
enc = get_tokenizer()
wins, total = defaultdict(int), defaultdict(int)
for p in pairs:
    encoded = encode_pair(enc, p, max_len=384)
    if encoded is None:
        continue
    chosen, rejected = encoded
    for key in (p["kind"], "all"):
        wins[key] += len(chosen) > len(rejected)    # "longer is better", ties count as wrong
        total[key] += 1
print({k: f"{wins[k] / total[k]:.3f} of {total[k]}" for k in sorted(total)})
EOF
```

```
{'all': '0.596 of 586', 'other_story': '0.571 of 198', 'shuffled': '0.204 of 191', 'truncated': '1.000 of 197'}
```

A token counter gets every `truncated` pair right and 0.596 overall. Keep these numbers next to your trained reward model's accuracies: an overall accuracy of 0.6 on its own proves little, and `truncated` accuracy alone does not show that the model understands endings. Only `shuffled` resists the length rule.

2. Probe your trained reward model with inputs it never saw in training. The snippet below scores four responses to the same prompt. On the tiny untrained stand-in model, to show the snippet runs, its numbers mean nothing (that it ranks "no end-of-text" highest is noise, not a finding). Run it on `data/models/reward_model.pt` after the DGX run and see whether repetition, a missing end-of-text or bare required words beat the real story:

```bash
.venv/bin/python - <<'EOF'
import os, torch
from alignment.models.checkpoints import load_reward_model
from alignment.data.instruct import EOS_ID, encode_prompt, encode_response, get_tokenizer, load_records

rm = load_reward_model(os.environ["RUNS"] + "/06-reward-model/reward_model.pt").eval()
enc = get_tokenizer()
record = load_records("data/instruct/TinyStories-Instruct-train.txt", skip=8941, limit=1)[0]
prompt, story = encode_prompt(enc, record), record["story"]
candidates = {
    "the real story": encode_response(enc, story),
    "story told twice": encode_response(enc, story + " " + story),
    "no end-of-text": encode_response(enc, story)[:-1],
    "only the words": encode_response(enc, "Give earthquake gentle. Give earthquake gentle."),
}
with torch.no_grad():
    for name, response in candidates.items():
        ids = torch.tensor([prompt + response])
        print(f"{name:18s} {rm(ids, torch.ones_like(ids)).item():+.4f}")
EOF
```

```
the real story     +0.3172
story told twice   +0.3340
no end-of-text     +1.2197
only the words     +0.3022
```

3. Change the mix. In a config copy, set `rejection_mix` to `{"other_story": 2.0, "truncated": 1.0, "shuffled": 1.0}` and rerun on the DGX. The held-out pairs use the same mix, so compare per-type accuracies, not the overall number.

## Exercises

1. What reward gap `r_c - r_r` makes the model 90% sure the chosen story wins?

<details><summary>Answer</summary>

sigmoid(x) = 0.9 gives x = ln(0.9 / 0.1) = ln 9, about 2.197. The table above agrees: a gap of 2 gives 0.881.

</details>

2. A broken reward model returns 0.0 for every input. What held-out accuracy does `05_reward_model.py` print, and what is its Bradley–Terry loss?

<details><summary>Answer</summary>

Accuracy 0.000: `evaluate` counts a win only when `chosen > rejected`, and every pair is a tie. The loss is ln 2, about 0.693, the `+0.0` row of the table.

</details>

3. In the "longer wins" experiment, `shuffled` pairs score 0.204 even though both sides have exactly the same characters. Why are their token counts not always equal?

<details><summary>Answer</summary>

GPT-2 tokenizes a word together with the whitespace in front of it (`" Once"` is one token). `shuffle_story` keeps the whitespace in its original places, so after shuffling a sentence can follow a newline instead of a space, and its first word is split differently. The characters match; the token counts can differ by a few.

</details>

4. `collate_pairs` puts all chosen rows first. How does `score_pairs` know which score belongs to which side?

<details><summary>Answer</summary>

For a batch of `B` pairs the forward pass returns `2B` scores. The first `B` are the chosen stories in batch order and the last `B` are the rejected ones in the same order, so `scores[:B]` and `scores[B:]` line up pair by pair.

</details>

5. Why would a truncated rejection without a final 50256 make the reward model's job too easy?

<details><summary>Answer</summary>

The score is read from the hidden state at the last real token. Every chosen sequence ends with 50256, so a truncated one ending with `.` would differ at exactly that position. The model could separate them by that one token and learn nothing about whether a story is finished.

</details>

## On this Mac / on the DGX

The full reward-model run pushes 17,459 pairs, 7,632,668 tokens, through the backbone with backward passes, about 1.8 times the 4.3 million tokens of the full SFT run. Chapter 5 measured full-size SFT at 1,700 to 2,300 tokens/s on this Mac (Apple M4 Max), so expect the reward model run to take longer than SFT here; the speed of this stage was not measured separately. On the DGX the script takes the CUDA path with bf16 autocast and float32 master weights, and your DGX numbers will be faster.

Per step, the reward model processes 16 sequences, like SFT. Its sequences average about 219 tokens (7,632,668 tokens over 34,918 sequences) against about 234 for SFT, but it runs almost twice as many steps (2,182 against 1,156).

As in Chapter 5, the log file is opened fresh at the config's `log_path` (`data/models/reward_log.jsonl` by default), so use a config copy for experiments to keep your real run's log.

## Recap

- A reward model maps a prompt and a response to one number. It is trained on preference pairs, not on absolute grades.
- Bradley–Terry: P(chosen wins) = sigmoid(r_c - r_r), loss = -log sigmoid(r_c - r_r). Only reward differences are trained, so the absolute level means nothing.
- The model is the SFT backbone plus `Linear(emb_dim, 1)` on the hidden state of the last real token, found from the attention mask; `Gemma3Model.hidden_states` gives that hidden state, and right padding does not change a score.
- Pairs are built automatically: the record's own story against another record's story, the story cut short, or its sentences shuffled. Every response, including the cut one, ends with end-of-text, so no single token gives the answer away.
- Accuracy is reported per type against a chance level of 0.5, and ties count as wrong. A length rule alone gets 1.000 on `truncated` and 0.596 overall, so read the types separately.
- The reward model knows only these three damages. RL will search for anything else it scores highly, which is reward hacking; Chapter 7 limits it with a KL penalty.

Next: [Chapter 7 — RLHF with PPO](07-ppo.md).
