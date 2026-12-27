# Chapter 12 — Evaluation, and the full runs

> You will tell a better model from one that has only learned to please its reward model, check the whole tutorial yourself, and run the full 270M chain on a Linux NVIDIA machine.

**Time:** ~50 min reading, ~5 min running on `tiny` (on `small` the evaluation and the side-by-side scripts take several minutes); the full 270M chain takes days of machine time. **Needs:** Chapter 10 and 11 outputs (`runs/tutorial/$SIZE/ppo/ppo_policy.pt`, `runs/tutorial/$SIZE/grpo/grpo_policy.pt`), plus the SFT and reward models.

## Why this matters

PPO and GRPO optimise one number: the reward model's score. The reward model is itself a trained guess about what a good story is, built from human stories and damaged copies of them (Chapter 9). Push hard enough on a guess and the policy finds its blind spots. This is **reward hacking**: the score goes up while the stories get worse.

You cannot catch reward hacking with the reward model, because it is the thing being fooled. You need measurements it does not control, and you need to read the stories. Your `small` chain has a textbook case: PPO's reward-model score is 4.5 times the SFT model's, and its stories use half as many of the words the prompt asked for.

## The idea

[`08_evaluate.py`](../08_evaluate.py) calls `Evaluator.from_args(args).run()` ([`alignment/evaluation/evaluator.py`](../alignment/evaluation/evaluator.py)), which gives the SFT, PPO and GRPO models the same held-out prompts, the same random seed and the same sampling settings, and reports for each:

**Table:** The six evaluation metrics, and whether the reward model has a say in them

| Metric | What it measures | Comes from the reward model? |
|---|---|---|
| `rm_score` | Mean reward-model score, the quantity PPO and GRPO optimise | Yes |
| `word_coverage` | Share of the prompt's required `Words:` that appear in the story | No: checked directly against the prompt |
| `eos_rate` | Share of stories that end with end-of-text within `max_new_tokens` | No |
| `mean_length` | Mean response length in tokens | No |
| `distinct_1`, `distinct_2` | Unique words, and unique word pairs, over all stories | No |

Word coverage is the most useful of these, because it is **verifiable**: the prompt says which words must appear, and a regular expression checks whether they do. No model is involved, so no model can be fooled.

The signature of reward hacking is a split between the columns:

**Table:** Patterns in the evaluation table and what each one suggests

| Pattern | What it suggests |
|---|---|
| `rm_score` up, everything else steady or up | Real improvement, as far as these metrics can tell |
| `rm_score` up, `word_coverage` down | The policy pleases the reward model without following the prompt |
| `rm_score` up, `eos_rate` down, `mean_length` up towards the limit | Stories that never end; the reward model may reward length or a style it over-values |
| `rm_score` up, `distinct_1` / `distinct_2` down | Repetition: the policy found phrases the reward model likes and reuses them |
| `rm_score` flat or down | RL did not help; check the RL logs (Chapters 10 and 11) |

## Code tour

Code excerpts leave out the Google-style docstrings; `...` marks code left out.

### Prompts

`Evaluator._load_prompts` reads the Instruct **valid** file, never used for training, keeps only records that list required words (`require_words=True`), and drops prompts too long to leave room for `max_new_tokens`. The presets ask for 16 (`tiny`), 100 (`small`) and 200 (`full`) prompts, and every one of them lists exactly three words.

### Same seed for every model

```python
@torch.no_grad()
def respond_and_score(self, model: torch.nn.Module) -> tuple[list[list[int]], list[float]]:
    ...
    torch.manual_seed(self.cfg["seed"])
    ctx = self.runtime.autocast()
    responses, scores = [], []
    batch_size = self.cfg["batch_size"]
    for start in range(0, len(self.prompts), batch_size):
        chunk = self.prompts[start:start + batch_size]
        out = generate(model, chunk, self.cfg["max_new_tokens"], self.cfg["temperature"], self.cfg["top_k"],
                       ctx=ctx, use_cache=kv_cache_enabled(self.cfg), top_p=self.cfg.get("top_p"))
        ...
```

`respond_and_score` resets the random generator before each model. If two models give the same probabilities, they draw the same tokens; differences in their stories come from the models, not from luck. Sampling uses temperature 0.8 and top-k 50, a little sharper than the RL runs (1.0). The same `use_kv_cache` switch as in the RL stages speeds this up (Chapter 6).

### The metrics

[`alignment/evaluation/metrics.py`](../alignment/evaluation/metrics.py) `word_coverage` searches for each required word as a whole word, ignoring case:

```python
hits = [re.search(r"\b" + re.escape(w.lower()) + r"\b", text) is not None for w in words]
return sum(hits) / len(hits)
```

`distinct_n` divides unique n-grams by all n-grams, over all stories together, splitting on spaces. [`tutorial/code/evaluation/metric_examples.py`](code/evaluation/metric_examples.py) runs both on hand-made examples (from the repository root, like every command in this chapter):

```bash
.venv/bin/python tutorial/code/evaluation/metric_examples.py
```

```
word_coverage('The Dog ran to the ball. A hotdog was there.', ['dog', 'Ball', 'run']) = 0.667
word_coverage('Tom jumped over the log.', ['jump']) = 0.000
word_coverage('Tom likes to jump.', ['jump']) = 1.000
distinct_1(['the cat sat on the mat']) = 0.833
distinct_2(['the cat the cat the cat']) = 0.400
distinct_2(['the cat sat', 'the cat ran']) = 0.750
```

"Dog" and "ball" count; "hotdog" does not count as "dog" (whole words only), and neither "ran" for "run" nor "jumped" for "jump" (no inflections). So coverage is a strict lower bound: compare models with each other, not against 1.0.

### Output

`Evaluator.run` evaluates each checkpoint, prints one row per model, prints the first `num_samples_to_print` (3) prompts with every model's story under it, and writes everything to the config's `out` (`runs/tutorial/$SIZE/eval/eval_results.json`). A model whose checkpoint is missing is skipped with a `[skip]` line, so you can evaluate the SFT model alone before RL exists (Chapter 10 used that with `--grpo none`).

## Run it

Every command runs from the repository root. Set the preset and the device:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

### Before you start

Evaluation needs both RL policies. PPO and GRPO are independent stages, so ask for each; stages whose output exists are skipped:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto ppo --device "$DEVICE"
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto grpo --device "$DEVICE"
```

```
[rebuild] pretrain: runs/tutorial/small/pretrain/best_model_params.pt exists, skipped (--force runs it again)
[rebuild] sft: runs/tutorial/small/sft/sft_model.pt exists, skipped (--force runs it again)
[rebuild] reward_model: runs/tutorial/small/reward_model/reward_model.pt exists, skipped (--force runs it again)
[rebuild] ppo: runs/tutorial/small/ppo/ppo_policy.pt exists, skipped (--force runs it again)
...
[rebuild] grpo: runs/tutorial/small/grpo/grpo_policy.pt exists, skipped (--force runs it again)
```

### The evaluation stage of the chain

```bash
.venv/bin/python 08_evaluate.py --config config/sizes/$SIZE/eval_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo runs/tutorial/$SIZE/ppo/ppo_policy.pt \
    --grpo runs/tutorial/$SIZE/grpo/grpo_policy.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device "$DEVICE"
```

With `SIZE=tiny` on the CPU (16 prompts, 64 new tokens):

```
[runtime] device=cpu dtype=float32 (weights float32)
[data] 16 held-out prompts from data/instruct/TinyStories-Instruct-valid.txt
[done] sft: rm_score 0.550, word_coverage 0.000, eos_rate 0.562, mean_length 49.375, distinct_1 0.408, distinct_2 0.932
[done] ppo: rm_score 0.549, word_coverage 0.000, eos_rate 0.562, mean_length 49.375, distinct_1 0.414, distinct_2 0.932
[done] grpo: rm_score 0.439, word_coverage 0.000, eos_rate 0.562, mean_length 51.500, distinct_1 0.404, distinct_2 0.931

model        rm_score  word_coverage       eos_rate    mean_length     distinct_1     distinct_2
sft             0.550          0.000          0.562         49.375          0.408          0.932
ppo             0.549          0.000          0.562         49.375          0.414          0.932
grpo            0.439          0.000          0.562         51.500          0.404          0.931

===== sample 1 =====
Write a story.
Words: escape, war, tall
Features: Dialogue
Summary: Tom and Lily escape from a scary house and find a cozy tree house in the forest where they meet Ben, who invites them to stay with him.
Story:
--- sft:
and make on ready John  was a small But's her! there always top didn so he went to my toy also's get that her of ball decided excited, They They They One day of decided their you smiled dinner for never see of in "What. they One.  on and cat
--- ppo:
and make on ready John  was a small But's her! there always top didn so he went to my toy also's get that her of ball decided excited, They They They One day of decided their you smiled dinner for never see of in "What. they One.  on and cat
--- grpo:
and make on ready John  was a small But's her! there always top didn so he went to my toy also's get that her of ball decided excited, They! They One day of decided their you smiled dinner for never see of in "What. they One.  on and cat
...
[saved] runs/tutorial/tiny/eval/eval_results.json
```

The `tiny` model is a 2-layer model trained on 205k tokens: its "stories" are word salad, and it uses none of the required words. The lesson it still teaches is the seed: the three models' stories for sample 1 are identical except for one token in GRPO's ("They!" for "They They"), because the RL runs moved the weights so little that almost every draw came out the same.

### Reading reward hacking in the small run

The `small` chain's results (produced by `tutorial/code/rebuild.py --size small` on an Apple M4 Max) are in `runs/tutorial/small/eval/eval_results.json`. [`tutorial/code/evaluation/results_table.py`](code/evaluation/results_table.py) reads such a file back, shows every change from the SFT row, and turns coverage into a count of words:

```bash
.venv/bin/python tutorial/code/evaluation/results_table.py --size "$SIZE"
```

With `SIZE=small` (100 held-out prompts, 256 new tokens):

```
runs/tutorial/small/eval/eval_results.json: 100 held-out prompts
model rm_score          word_coverage     eos_rate          mean_length       distinct_1        distinct_2        
sft      0.361             0.053             0.950           174.840             0.111             0.438          
ppo      1.632 (+1.271)    0.027 (-0.027)    0.920 (-0.030)  182.960 (+8.120)    0.097 (-0.014)    0.399 (-0.039) 
grpo     3.192 (+2.830)    0.047 (-0.007)    0.730 (-0.220)  215.000 (+40.160)   0.099 (-0.012)    0.423 (-0.015) 
sft: about 16 of 300 required words used
ppo: about 8 of 300 required words used
grpo: about 14 of 300 required words used
```

Read it with the pattern table:

- **PPO**: `rm_score` 0.361 → 1.632 while `word_coverage` halves, 0.053 → 0.027, and both distinct-n fall. "rm_score up, coverage down" and "diversity down": the policy pleases the reward model without following the prompt. End-of-text stays close (0.95 → 0.92).
- **GRPO**: the highest `rm_score`, 3.192, nearly nine times the SFT model's. Coverage barely moves (16 → 14 words), but `eos_rate` falls from 0.95 to 0.73 and `mean_length` rises by 40 tokens: "eos down, length up". The reward model appears to like longer stories; Chapter 9's "longer wins" shortcut is the suspect, and a story cut off at 256 tokens is longer than most finished ones.
- **Both**: the reward model says both RL models are far better. None of the independent columns agrees.

Be honest about the noise too. Coverage counts are small: 16, 8 and 14 words out of 300. Even the SFT model uses only 5% of the required words: a 30M-parameter model pre-trained for about half an hour rarely manages to fit them in. A difference of 8 words could partly be luck (the "Experiments" section measures how much one seed moves the numbers). What makes the PPO verdict convincing is that coverage, distinct-1, distinct-2 and the end-of-text rate all moved the wrong way at once, while the RL log showed the KL climbing without levelling off (Chapter 10).

### Reading the stories side by side

The table tells you where to look; the stories tell you what happened. The evaluator printed three prompts with all three stories and saved them in the file's `samples`; this is the start of sample 1 of the `small` run, in the evaluator's format (each story is cut after its first lines; GRPO's last line is the end of its story):

```
===== sample 1 =====
Write a story.
Words: escape, war, tall
Features: Dialogue
Summary: Tom and Lily escape from a scary house and find a cozy tree house in the forest where they meet Ben, who invites them to stay with him.
Story:
--- sft:
Once upon a time, there was a little girl named Lily. She loved to play outside in the park with her friends. One day, she saw a big tree with big tree. 
...
--- ppo:
Once upon a time, there was a little ones. The house was very tall and had many friends. One day, a big house came to the house. The house was very old and very big.
...
--- grpo:
Tom and Lily were playing in the backyard. They saw a big tree with many animals, but they did not want to know how to use the tree. They looked at the tree and said, "We are in trouble. We like to take the tree to get the tree. We are going on a trip."
...
Lily and Tom were sad. They said, "I'm sorry, but you did not mean. We did not want to fall in." They thought the tree
```

For each prompt, read the SFT story first, then PPO's and GRPO's, and ask:

- Are the required words there, and used in a sentence that makes sense, or just dropped in? (In sample 1 only PPO's story has one of the three words, "tall": "The house was very tall".)
- Does the story follow the summary and the listed features (dialogue, a bad ending)? (GRPO opens with the summary's two names; SFT and PPO open with "Once upon a time".)
- Does it end, or stop mid-sentence at the token limit? (GRPO's sample 1 stops mid-sentence: "They thought the tree".)
- Does a phrase repeat, inside one story or across all of them? The same opening or closing line in every RL story is a classic sign of reward hacking.
- Is it better than the SFT story, or just different?

To read more than three, use [`sample.py`](../sample.py) on any prompt you like. It samples from one checkpoint; the same `--seed` for every model keeps the comparison fair:

```bash
for CKPT in runs/tutorial/$SIZE/sft/sft_model.pt runs/tutorial/$SIZE/ppo/ppo_policy.pt \
            runs/tutorial/$SIZE/grpo/grpo_policy.pt; do
  .venv/bin/python sample.py --checkpoint "$CKPT" --device "$DEVICE" --seed 0 --max_new_tokens 256 \
      --instruction "A dog finds a lost ball in the park and gives it back to a girl." --words "dog, ball, happy"
done
```

With `SIZE=small` on the Apple GPU (the prompt template is printed once per model; it is shown only once here):

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[checkpoint] runs/tutorial/small/sft/sft_model.pt: language-model checkpoint (04 / 06 / 07), 30,260,736 parameters
--- sample 1/1 (167 tokens, ended with <|endoftext|>) ---
Write a story.
Words: dog, ball, happy
Summary: A dog finds a lost ball in the park and gives it back to a girl.
Story: Once upon a time, there was a little girl namedSarah. She was playing in her toy under her bed, and she was a very good dog. She was so happy and knew her owner would take her in the park.
One day, the dog was playing with a ball near the park. The dog was getting very good for her. Suddenly, a tiny bug started to get hurt. The bug flew away to the park.
...
[checkpoint] runs/tutorial/small/ppo/ppo_policy.pt: language-model checkpoint (04 / 06 / 07), 30,260,736 parameters
--- sample 1/1 (174 tokens, ended with <|endoftext|>) ---
...
Story: Once upon a time, there was a little girl namedSarah. She loved to play with her toys and make it a lot for her hair. One day, while she was playing, her ball was running away in her backyard.
Tilly was so happy. She ran to the ball and started to play with it. Suddenly, she felt a bit sad that the ball started to move. It was a bad boy to play in the ball. 
...
[checkpoint] runs/tutorial/small/grpo/grpo_policy.pt: language-model checkpoint (04 / 06 / 07), 30,260,736 parameters
--- sample 1/1 (218 tokens, ended with <|endoftext|>) ---
...
Story: Once upon a time, there was a little boy named Tim. Tim loved to play with the ball with his ball. One day, he saw a big, green ball. The ball started to run and jump in it. Tim liked to play with the ball.
...
Tim and the dog were a little dog. They were happy and played with the ball all day. They had a friend, a new friend, a boy named Tim. Tim did not want to play with the big, friendly dog. The dog was happy to play with the ball. The moral of the story is to hear bad for helping us to play with us.
```

All three use the three words and end; the GRPO story is the longest (218 tokens) and repeats "the ball" and "the dog" over and over, with a moral tacked on at the end. On the Apple GPU these samples are not bit-for-bit repeatable; on the CPU they are. With `SIZE=tiny` the loop prints the same kind of word salad as the evaluation above.

How often does an RL model's story differ from the SFT model's at all? [`tutorial/code/evaluation/diff_check.py`](code/evaluation/diff_check.py) runs the evaluator's sampling for all three models on the first 16 prompts and compares token by token:

```bash
.venv/bin/python tutorial/code/evaluation/diff_check.py --size "$SIZE" --limit 16 --device "$DEVICE"
```

With `SIZE=small`:

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] 16 held-out prompts from data/instruct/TinyStories-Instruct-valid.txt
ppo: 0/16 responses identical to SFT; first differing token in the others: [9, 8, 0, 0, 7, 0, 16, 0, 5, 8, 10, 8, 8, 10, 10, 0]
   RM score differences: [4.96, 4.26, -7.89, 8.99, 2.02, 3.01, 2.6, 2.45, 3.53, -0.32, -4.99, -1.37, 0.84, 6.01, 3.34, -3.36]
grpo: 0/16 responses identical to SFT; first differing token in the others: [0, 27, 7, 0, 3, 0, 19, 8, 0, 12, 25, 17, 28, 7, 0, 2]
   RM score differences: [8.43, 3.85, 0.2, 4.68, 0.59, 1.33, 2.18, 2.98, 10.82, 1.25, -2.44, 0.06, 8.17, 0.62, 2.38, 1.28]
```

On `small` every RL story differs from SFT's within its first 28 tokens, and one story's reward-model score moves by up to 10.8. Most GRPO differences are positive: GRPO wins prompt by prompt, not just on average. On `tiny` the same script found 10 of 16 PPO stories and 7 of 16 GRPO stories identical to SFT's, with score differences of at most 1.76.

## Experiments

These use Chapter 10's [`tutorial/code/ppo/config_variant.py`](code/ppo/config_variant.py) with `--stage eval`: it copies the preset's eval config with one value changed into its own folder, and points `out` there.

### 1. Greedy decoding

```bash
GCFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage eval \
       --name eval_greedy --set temperature=0)
.venv/bin/python 08_evaluate.py --config "$GCFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo runs/tutorial/$SIZE/ppo/ppo_policy.pt \
    --grpo runs/tutorial/$SIZE/grpo/grpo_policy.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device "$DEVICE" > /dev/null
.venv/bin/python tutorial/code/evaluation/results_table.py --results runs/tutorial/$SIZE/eval_greedy/eval_results.json
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/eval_greedy/eval_config.json (temperature=0)
runs/tutorial/tiny/eval_greedy/eval_results.json: 16 held-out prompts
model rm_score          word_coverage     eos_rate          mean_length       distinct_1        distinct_2        
sft      1.355             0.000             0.000            64.000             0.007             0.007          
ppo      1.355 (+0.000)    0.000 (+0.000)    0.000 (+0.000)   64.000 (+0.000)    0.007 (+0.000)    0.007 (+0.000) 
grpo     1.355 (+0.000)    0.000 (+0.000)    0.000 (+0.000)   64.000 (+0.000)    0.007 (+0.000)    0.007 (+0.000) 
...
```

Greedy decoding makes the weak `tiny` model repeat one token to the limit: `distinct_1` falls from 0.408 to 0.007, no story ends, and the reward model scores the repetition 1.355, *higher* than the sampled stories (0.550). A reward model that likes degenerate text is exactly what RL will find. Evaluate RL models at the temperature you compare them at; a change of decoding settings moves distinct-n and even `rm_score` more than a change of model. Run it with `SIZE=small` to see what greedy decoding does to a model that can write.

### 2. How much does the seed move the numbers?

```bash
SCFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage eval \
       --name eval_seed7 --set seed=7)
.venv/bin/python 08_evaluate.py --config "$SCFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo runs/tutorial/$SIZE/ppo/ppo_policy.pt \
    --grpo runs/tutorial/$SIZE/grpo/grpo_policy.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device "$DEVICE" > /dev/null
.venv/bin/python tutorial/code/evaluation/results_table.py --results runs/tutorial/$SIZE/eval_seed7/eval_results.json
```

With `SIZE=tiny`:

```
[config_variant] runs/tutorial/tiny/eval_seed7/eval_config.json (seed=7)
runs/tutorial/tiny/eval_seed7/eval_results.json: 16 held-out prompts
model rm_score          word_coverage     eos_rate          mean_length       distinct_1        distinct_2        
sft      0.718             0.000             0.562            44.500             0.451             0.943          
ppo      0.683 (-0.035)    0.000 (+0.000)    0.625 (+0.062)   44.062 (-0.438)    0.467 (+0.016)    0.948 (+0.004) 
grpo     0.512 (-0.206)    0.000 (+0.000)    0.500 (-0.062)   46.062 (+1.562)    0.446 (-0.005)    0.941 (-0.003) 
...
```

The same SFT model scores 0.550 with seed 2024 and 0.718 with seed 7: a difference of 0.17 from luck alone, on 16 prompts. GRPO's gap to SFT moved from -0.111 to -0.206. On `small`, run this and compare with the chain's table: if the SFT row moves by more than PPO's word-coverage gap, that gap is noise. More prompts (`num_prompts` in a variant, or the 200 of `full`) shrink the spread.

### 3. One model only

Pass a path that does not exist for `--ppo` and `--grpo`, as Chapter 10 did with `--grpo none`. The script prints `[skip] ppo: no checkpoint at ...` and evaluates what exists. On the full run, do this right after the reward model, so you have a baseline row before any RL runs (the checklist below does).

## The tutorial checker and CI

[`tutorial/check_tutorial.py`](check_tutorial.py) is how the chapters prove they are self-sufficient: it runs each chapter's blocks in order in one bash session from the repository root (`set -euo pipefail`, a time limit and a log per block under `runs/tutorial/check/`), exports `--size` and `--device` as `SIZE` and `DEVICE`, and stops at the first failure. Blocks marked `skip-check` (a hidden HTML comment above the fence, with its reason) are not run: environment setup, NVIDIA-only commands and multi-hour runs. `--list` shows the blocks without running anything:

```bash
.venv/bin/python tutorial/check_tutorial.py --list --chapters 12
```

```
12-evaluation.md: 22 bash blocks, 11 run, 11 skipped
  line   79  block  1  run     .venv/bin/python tutorial/code/evaluation/metric_examples.py
  line  102  block  2  run     SIZE=${SIZE:-small}                    # tiny | small | full, or your 
  line  111  block  3  run     .venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto ppo --
...
  line  367  block 11  skip (runs every chapter (tens of minutes); this chapter is one of them)  .venv/bin/python tutorial/check_tutorial.py --size tiny --device cpu
  line  383  block 13  skip (the whole test suite and linter, which CI runs)  .venv/bin/ruff check .
  line  467  block 18  skip (the full 270M pre-training, days on one NVIDIA GPU)  SIZE=full
...
```

To check the whole tutorial yourself, from the data chapter to this one, on the `tiny` preset and the CPU (the setting the chapters' `tiny` outputs come from):

<!-- skip-check: runs every chapter (tens of minutes); this chapter is one of them -->
```bash
.venv/bin/python tutorial/check_tutorial.py --size tiny --device cpu
```

Two stricter forms. `--fresh` copies the repository's files (not `runs/`, `.venv` or other ignored files) to a new folder, creates a fresh `.venv` there with uv and runs everything in it, which proves that nothing depends on files only your copy has. To save the download it links your existing data files into the copy; add `--download` to skip the links, so the chapters download and prepare the data themselves with an empty Hugging Face cache, exactly as on a new machine (about 3.5 GB). `--repeat --device cpu` deletes `runs/tutorial/tiny/`, runs the whole chain twice and compares every stage's final numbers (`tutorial/code/rebuild.py --metrics`); on the CPU they must be identical, and the chapters' CPU outputs (for example Chapter 10's PPO run) did repeat exactly. GPUs are not bit-for-bit repeatable, so do not use `--repeat` with `cuda` or `mps`.

<!-- skip-check: reruns the whole tutorial in a fresh copy, and then the chain twice -->
```bash
.venv/bin/python tutorial/check_tutorial.py --fresh --size tiny --device cpu
.venv/bin/python tutorial/check_tutorial.py --fresh --download --size tiny --device cpu
.venv/bin/python tutorial/check_tutorial.py --repeat --size tiny --device cpu
```

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push and pull request on a CPU-only Ubuntu machine: Python 3.12 with uv, CPU-only PyTorch, `requirements-dev.txt`, then `ruff check .` and `pytest`. The test suite includes an end-to-end CPU run of stages 04–08 on a tiny random model. A step that runs `check_tutorial.py --fresh --size tiny` is already written in the file, commented out until the checker is merged. Run the same checks locally before you push:

<!-- skip-check: the whole test suite and linter, which CI runs -->
```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

## The full 270M chain on Linux (DGX GB10, RTX 4090)

Everything so far ran on `tiny` and `small`. The `full` preset is the real Gemma 3 270M shape (164.7M parameters with the GPT-2 vocabulary) with the shipped settings: 150,000 pre-training micro-batches, then SFT, the reward model, 500 PPO steps, 500 GRPO steps and a 200-prompt evaluation. On this tutorial's Apple M4 Max, pre-training alone would take about 68.5 hours (Chapter 4); it is meant for an NVIDIA GPU. No NVIDIA timings are quoted here because none were measured: every number you see on your machine comes from your own run.

### Memory, before you start

[`tutorial/code/evaluation/memory_budget.py`](code/evaluation/memory_budget.py) multiplies the memory out from the preset's configs. It builds the model on PyTorch's `meta` device (shapes only, no memory) to count parameters, so it runs on any machine:

```bash
.venv/bin/python tutorial/code/evaluation/memory_budget.py --size full
```

```
[full] 164,654,976 parameters (0.66 GB as fp32 weights)
Pre-training / SFT / reward model (weights + gradients + AdamW, without activations):
  autocast     16 bytes/parameter ->   2.63 GB (weights 4, grads 4, master 0, AdamW 4+4)
  bf16_master  16 bytes/parameter ->   2.63 GB (weights 2, grads 2, master 4, AdamW 4+4)
  bf16_pure     8 bytes/parameter ->   1.32 GB (weights 2, grads 2, master 0, AdamW 2+2)
[data] 5000 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
PPO: 8 responses per step, longest prompt 117 + 256 new = 373 tokens
  policy (trained, autocast)      2.63 GB
  reference + reward model        1.32 GB  (frozen, fp32 weights only)
  logits of one forward pass      1.50 GB  (bf16 + fp32 copy + fp32 log-softmax)
  KV cache while sampling        0.055 GB  (bf16; 0.055 GB without the rolling buffer)
  sum                             5.51 GB + activations of the backward pass
[data] 5000 prompts from data/instruct/TinyStories-Instruct-train.txt (skip 40000)
GRPO: 16 responses per step, longest prompt 117 + 256 new = 373 tokens
  policy (trained, autocast)      2.63 GB
  reference + reward model        1.32 GB  (frozen, fp32 weights only)
  logits of one forward pass      3.00 GB  (bf16 + fp32 copy + fp32 log-softmax)
  KV cache while sampling        0.110 GB  (bf16; 0.110 GB without the rolling buffer)
  sum                             7.06 GB + activations of the backward pass
```

Check the arithmetic by hand:

- **Weights, gradients, optimizer.** 164,654,976 × 16 bytes = 2.63 GB in the default `autocast` mode: a float32 weight (4), its gradient (4) and AdamW's two moments (4 + 4). `bf16_master` (Chapter 4) also needs 16: bf16 weight and gradient (2 + 2), the float32 master (4) and the moments (4 + 4).
- **The two frozen models.** The reference and the reward model's backbone are float32 weights only: 2 × 164.7M × 4 = 1.32 GB.
- **Logits.** One forward pass over 8 rows × 373 tokens produces 8 × 373 × 50,257 = 150M logits: 0.30 GB in bf16, plus the float32 copy and log-softmax that `token_logprobs` makes (0.60 GB each), 1.50 GB. GRPO's 16 rows double it. At this model size the vocabulary, not the transformer, dominates the activations.
- **KV cache.** Per token and layer, one key and one value head (multi-query attention) of 256 channels in bf16: 2 × 1 × 256 × 2 = 1,024 bytes; × 18 layers × 373 tokens × 8 rows = 55 MB. Tiny next to the logits, and the rolling buffer saves nothing here because 373 tokens fit inside the 512-token window (Chapter 6).

The activations kept for the backward pass are not in the sum: they depend on the kernels, so measure them. Chapter 4 measured 12.7 GB for a whole pre-training micro-batch (8 × 512) on the Mac. A 24 GB RTX 4090 has room for every stage at the shipped settings by this arithmetic, but the first minutes of each run with `nvidia-smi` are the real test. The DGX GB10's GPU shares 128 GB of memory with its CPU (Chapter 0), so memory is not the limit there.

### Keep the runs alive: tmux

The stages run for hours to days, usually over SSH. `tmux` keeps a terminal session running on the machine after you disconnect. Install it once (`sudo apt install tmux` on Ubuntu, including DGX OS), then:

<!-- skip-check: interactive terminal multiplexer -->
```bash
tmux new -s chain            # a new session named "chain"; run the commands below inside it
# detach:    press Ctrl-b, then d      (the session keeps running; you can log out)
# reattach:  tmux attach -t chain
# list:      tmux ls
```

Inside the session, pipe each stage through `tee -a` into a log file, so the output survives the session too. Chapter 4 shows the `nohup` alternative for pre-training. Every command below runs from the repository root, inside `tmux`.

### The checklist

**1. Environment and GPU.** Set up `.venv` on the Linux machine as in Chapter 0 (a CUDA build of PyTorch; on the GB10, one for aarch64). Then:

<!-- skip-check: needs an NVIDIA GPU and driver -->
```bash
nvidia-smi
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

The second line must print `True` for CUDA and for bf16. Run the tests and the linter (previous section) and do not start a long run until they pass.

**2. Data.** The token files from Chapter 3 (`data/processed_datasets/train.bin` and `validation.bin`); stages 04–08 download TinyStories-Instruct to `data/instruct/` on first use.

<!-- skip-check: downloads and tokenizes the whole TinyStories dataset (network, long) -->
```bash
.venv/bin/python 01_data_preparation.py
```

**3. Pre-training** (Chapter 4). It resumes: if it stops, run the same command again and it prints `[resume] continuing at micro-batch N`.

<!-- skip-check: the full 270M pre-training, days on one NVIDIA GPU -->
```bash
SIZE=full
mkdir -p runs/tutorial/$SIZE
.venv/bin/python 02_pre_training.py --training_config config/sizes/$SIZE/training_config.json \
    --model_config config/sizes/$SIZE/model_config.json --out_dir runs/tutorial/$SIZE/pretrain \
    --device cuda 2>&1 | tee -a runs/tutorial/$SIZE/pretrain.log
```

Watch: the validation loss starts near 10.8 (ln 50,257, uniform guessing) and falls steeply, then slowly; the learning rate rises to 1e-4 by micro-batch 1,000 and then decays (Chapter 4 has the full list).

**4. SFT and the reward model** (Chapters 8 and 9).

<!-- skip-check: full 270M SFT and reward model, hours on one NVIDIA GPU -->
```bash
SIZE=full
.venv/bin/python 04_sft.py --config config/sizes/$SIZE/sft_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --init runs/tutorial/$SIZE/pretrain/best_model_params.pt \
    --out runs/tutorial/$SIZE/sft/sft_model.pt --device cuda 2>&1 | tee -a runs/tutorial/$SIZE/sft.log
.venv/bin/python 05_reward_model.py --config config/sizes/$SIZE/reward_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --out runs/tutorial/$SIZE/reward_model/reward_model.pt --device cuda 2>&1 | tee -a runs/tutorial/$SIZE/reward_model.log
```

Watch: SFT's final line `(eval loss A, was B before SFT)` with A clearly below B; the reward model's held-out accuracy per rejection type (`other_story`, `shuffled`, `truncated`), each well above 0.5. A type near 0.5 is a blind spot RL will exploit.

**5. Baseline evaluation, before any RL.** A copy of the eval config with its own `out`, and `none` for the RL models, so they are skipped:

<!-- skip-check: full 270M evaluation, needs the full SFT and reward models -->
```bash
SIZE=full
BCFG=$(.venv/bin/python tutorial/code/ppo/config_variant.py --size "$SIZE" --stage eval --name eval_sft_only)
.venv/bin/python 08_evaluate.py --config "$BCFG" --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo none --grpo none \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device cuda
```

**6. PPO and GRPO** (Chapters 10 and 11), each in its own `tmux` window (`Ctrl-b`, then `c`) or one after the other. They are independent; run them together only if `nvidia-smi` shows room for both (about 5.5 + 7.1 GB plus activations by the arithmetic above). Consider `"use_kv_cache": true` in a copy of the configs (Chapter 10, Experiment 2) to cut the sampling time that dominates every step.

<!-- skip-check: full 270M PPO and GRPO, 500 steps each, hours on one NVIDIA GPU -->
```bash
SIZE=full
.venv/bin/python 06_ppo.py --config config/sizes/$SIZE/ppo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/ppo/ppo_policy.pt --device cuda 2>&1 | tee -a runs/tutorial/$SIZE/ppo.log
.venv/bin/python 07_grpo.py --config config/sizes/$SIZE/grpo_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt \
    --out runs/tutorial/$SIZE/grpo/grpo_policy.pt --device cuda 2>&1 | tee -a runs/tutorial/$SIZE/grpo.log
```

Neither can resume: a stopped run starts again from the SFT model when you rerun the command. Each saves its policy every 50 steps and at the end, overwriting the file; to keep a checkpoint from before a run goes wrong, copy it aside (`cp runs/tutorial/full/ppo/ppo_policy.pt runs/tutorial/full/ppo/ppo_policy_step150.pt`). Watch, with `tutorial/code/ppo/log_summary.py` on the JSONL log (or in W&B if you are logged in, since `full` uses `"logger": "auto"`):

- `kl` growing slowly and levelling off; a steady climb like `small`'s (Chapter 10) is the warning.
- `len` and `eos` near the SFT model's; GRPO's `eos` fell late on `small` (Chapter 11).
- `value_loss` falling early (PPO), `group std` well above 0 (GRPO), `clipfrac` small.
- `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 60` in another window: memory steady after the first steps, utilization high. If it shows no memory figure (the GB10's GPU uses the shared system memory), watch `free -h` instead.

**7. Final evaluation.**

<!-- skip-check: full 270M evaluation, needs every full checkpoint -->
```bash
SIZE=full
.venv/bin/python 08_evaluate.py --config config/sizes/$SIZE/eval_config.json \
    --model_config config/sizes/$SIZE/model_config.json \
    --sft runs/tutorial/$SIZE/sft/sft_model.pt --ppo runs/tutorial/$SIZE/ppo/ppo_policy.pt \
    --grpo runs/tutorial/$SIZE/grpo/grpo_policy.pt \
    --reward_model runs/tutorial/$SIZE/reward_model/reward_model.pt --device cuda
.venv/bin/python tutorial/code/evaluation/results_table.py --size "$SIZE"
```

Read it with the pattern table at the top of this chapter. A good result has PPO and GRPO above SFT in `rm_score` with `word_coverage`, `eos_rate` and `distinct_2` no worse. If a policy is hacking, an earlier checkpoint you copied aside may be better: evaluate it with `--ppo` pointing at it.

You can also run steps 3–7 with one command, `tutorial/code/rebuild.py --size full --upto ppo --device cuda` and then `--upto eval`; it skips every finished stage. PPO and GRPO write their policy every 50 steps, so `rebuild.py` reads the `step` stored in it and reruns a stage that stopped before `max_steps`.

## Exercises

1. A required word is "jump" and the story says "Tom jumped over the log." What does `word_coverage` count for that word, and why?

<details><summary>Answer</summary>

0 for that word (the metric examples printed `0.000`). The search is for the whole word "jump" (`\bjump\b`); "jumped" continues with "ed", so there is no word boundary after "jump". Inflections do not count, so coverage underestimates how well a story follows the prompt. It is still fair for comparing models, since every model is measured the same way.
</details>

2. After GRPO on `small`, `rm_score` rose from 0.361 to 3.192, `word_coverage` barely changed, `eos_rate` fell from 0.95 to 0.73 and `mean_length` rose by 40 tokens. Improvement or hacking?

<details><summary>Answer</summary>

Most likely hacking. Coverage did not improve, many more stories now run to the token limit without ending, and the stories got longer: the reward model seems to reward length or something correlated with it. Confirm by reading samples (GRPO's sample 1 stops mid-sentence), then check the reward model's held-out accuracy on truncated stories (Chapter 9), and try a larger `kl_coef`, a lower learning rate or fewer steps.
</details>

3. Why does `Evaluator.respond_and_score` call `torch.manual_seed` inside the function rather than once at the start of the script?

<details><summary>Answer</summary>

So that every model starts sampling from the same random state. With one seed at the start, the PPO model would sample with the generator left over after the SFT model's draws, and its stories would differ from SFT's even if its weights were identical.
</details>

4. Greedy decoding made the `tiny` reward model score its models higher (1.355) than sampling did (0.550). What does that say about the reward model, and what would PPO do with it?

<details><summary>Answer</summary>

The reward model gives a story that repeats one token 64 times a better score than the model's sampled stories: it was never trained on such degenerate text (its rejected examples are another story, a truncated story and a shuffled one), so it has no reason to score it low. PPO would push the policy towards that repetition, with only the KL penalty in the way. Adding repetitive and never-ending stories to the reward model's rejected examples closes the hole.
</details>

5. On `full`, PPO's logits take 1.50 GB per forward pass. If you raised `max_new_tokens` to 512, what would that number become, and would the KV cache still be negligible?

<details><summary>Answer</summary>

Tokens grow from 117 + 256 = 373 to 117 + 512 = 629, so the logits grow by 629 / 373: about 2.53 GB. The KV cache grows less than proportionally: past 512 tokens the 15 sliding-window layers hold only 512 entries, the 3 global layers all 629, so 8 rows × 1,024 bytes × (15 × 512 + 3 × 629) = 78 MB (without the rolling buffer, 18 × 629 entries: 93 MB). Still negligible next to the logits. Check with `memory_budget.py` on a preset copy with the new value.
</details>

## Troubleshooting

- **`[skip] ppo: no checkpoint at ...`**: the PPO stage has not run for this `SIZE`; run the "Before you start" block, or Chapter 10.
- **Very different numbers from the ones here**: on the CPU they should match exactly for the same files; on a GPU, sampling differs in the last digits and stories diverge after the first different token. Compare models within one evaluation run, never across machines.
- **`word_coverage` is 0 for every model**: normal for `tiny` (it cannot write the words); on your own data, check that the prompts list `Words:` (only those are loaded).
- **The evaluation is slow**: set `"use_kv_cache": true` in a copy of the eval config (`config_variant.py --stage eval --set use_kv_cache=true`), or lower `num_prompts` for a quick look (and accept more noise).
- **`check_tutorial.py` stops at a block**: it prints the block and the path of its log under `runs/tutorial/check/<chapter>/`; read the log, fix, and rerun with `--chapters NN` for that chapter only.
- **Out of memory on the 4090**: lower `batch_size` (PPO), `prompts_per_step` (GRPO) or `batch_size` (evaluation) in a copy of the preset; the logits shrink in proportion.

## On your hardware

**Mac (Apple GPU).** Everything in this chapter's "Run it" runs on a Mac. The `small` evaluation (100 prompts × 3 models × up to 256 tokens) was not timed separately here; `diff_check.py` on 16 of those prompts took under a minute and a half on an M4 Max, so expect several minutes for all 100. The full chain is not meant for a Mac: on an M4 Max pre-training would take about 68.5 hours and PPO about 4 hours (Chapters 4 and 10); GRPO was not timed at that size.

**Linux, NVIDIA DGX GB10.** An Arm (aarch64) machine whose Blackwell GPU shares 128 GB with the CPU. Every stage of the full chain fits with room to spare by the arithmetic above; the limit is time. Use the checklist above with `--device cuda` (or `auto`), inside `tmux`.

**Linux, NVIDIA RTX 4090.** 24 GB on an x86-64 machine with bf16 support. The parameter state of every stage (2.63 GB trained plus up to 1.32 GB frozen) and the logits (1.50 GB PPO, 3.00 GB GRPO) leave most of the card for the backward pass's activations; watch `nvidia-smi` in the first minutes of each stage. If GRPO runs out of memory, halve `prompts_per_step` in a copy of the preset.

## Recap

- Evaluate every model on the same held-out prompts, with the same seed and sampling settings, so differences come from the models.
- `rm_score` is what RL optimised, so it cannot be trusted alone; `word_coverage`, `eos_rate`, `mean_length` and distinct-n are measured without the reward model.
- On `small`, PPO raised `rm_score` 4.5-fold while halving word coverage, and GRPO raised it nearly 9-fold while its stories stopped ending: two kinds of reward hacking, confirmed by reading the stories.
- Small evaluations are noisy: on `tiny` the seed alone moved the SFT score by 0.17; judge a change by several columns at once.
- `tutorial/check_tutorial.py --size tiny --device cpu` runs every command of the tutorial; CI runs the linter and the tests on every push.
- For the full 270M chain on a DGX GB10 or RTX 4090: memory arithmetic first (2.63 GB trained, 1.32 GB frozen, 1.5–3.0 GB of logits), then each stage in `tmux` with `tee`, a baseline evaluation before RL, and copies of RL checkpoints before they are overwritten.

This is the last chapter.

## Where to go next

- **Turn on the KV cache for RL and evaluation.** Sampling is over 90% of an RL step, and `"use_kv_cache": true` made a `small` rollout 2.4x faster (Chapter 10). Make it the default in your own preset and spend the saved time on more steps.
- **A better reward model.** The rejected stories are synthetic (another record's story, a truncated story, a shuffled one). Add rejection types for what your RL runs exploited: stories missing a required word (PPO on `small`), stories that never end (GRPO on `small`), repeated tokens (greedy `tiny`), all built from your own policy's samples. Every blind spot you close is one less way to hack.
- **Use the verifiable signal directly.** Word coverage needs no model. Adding it to the reward (for example the reward-model score plus a bonus per required word present) gives the policy something it cannot fake, and is a good GRPO experiment: GRPO only needs a score per response.
- **Tune the KL strength and the learning rate.** Try `kl_coef` 0.02 and 0.1, and the lower learning rate of Chapter 10's Experiment 3 on `small`. Too little restraint invites hacking; too much and the policy never leaves the SFT model.
- **Choose checkpoints by evaluation, not by the last step.** Lower `save_every`, copy each checkpoint aside, evaluate them all, and keep the one with the best balance of `rm_score` and the independent columns.
- **Train the Mixture-of-Experts model through the chain.** Chapter 7's MoE variant stops after pre-training; take it through SFT, the reward model and RL, and compare with the dense model at every stage.
- **Try the paper's precision scheme in the RL stages.** Every stage config takes `"precision": "bf16_master"` (Chapter 4); measure whether bf16 weights with float32 masters change the speed, the memory and the results of PPO and GRPO at the full size.
