# Chapter 9 — Evaluation, reward hacking and running it all on the DGX

> You will learn to tell a better model from one that has only learned to please its reward model, and then run the whole pipeline, from raw data to an evaluated RLHF model, on the DGX GB10.

**Time:** ~40 min reading, ~2 min running here; the full DGX pipeline takes days of machine time.  **Prerequisite:** [Chapter 8 — RLHF with GRPO](08-grpo.md).

## Why this matters

PPO and GRPO optimise one number: the reward model's score. The reward model is itself a trained guess about what a good story is, built from human stories and damaged copies of them (Chapter 6). Push hard enough on a guess and the policy finds its blind spots. This is **reward hacking**: the score goes up while the stories get worse.

You cannot catch reward hacking with the reward model, because it is the thing being fooled. You need measurements it does not control, and you need to read the stories.

## The idea

[`08_evaluate.py`](../08_evaluate.py) calls `Evaluator.from_args(args).run()` ([`alignment/evaluation/evaluator.py`](../alignment/evaluation/evaluator.py)), which gives the SFT, PPO and GRPO models the same held-out prompts, the same random seed and the same sampling settings, and reports for each:

| Metric | What it measures | Comes from the reward model? |
|---|---|---|
| `rm_score` | Mean reward-model score, the quantity PPO and GRPO optimise | Yes |
| `word_coverage` | Share of the prompt's required `Words:` that appear in the story | No: checked directly against the prompt |
| `eos_rate` | Share of stories that end with end-of-text within `max_new_tokens` | No |
| `mean_length` | Mean response length in tokens | No |
| `distinct_1`, `distinct_2` | Unique words, and unique word pairs, over all stories | No |

Word coverage is the most useful of these, because it is **verifiable**: the prompt says which words must appear, and a regular expression checks whether they do. No model is involved, so no model can be fooled.

The signature of reward hacking is a split between the columns:

| Pattern | What it suggests |
|---|---|
| `rm_score` up, everything else steady or up | Real improvement, as far as these metrics can tell |
| `rm_score` up, `word_coverage` down | The policy pleases the reward model without following the prompt |
| `rm_score` up, `eos_rate` down, `mean_length` up to the limit | Stories that never end; the reward model may be rewarding length or a style it over-values |
| `rm_score` up, `distinct_1`/`distinct_2` down | Repetition: the policy has found a few phrases the reward model likes and reuses them |
| `rm_score` flat or down | RL did not help; check the RL logs (Chapters 7 and 8) |

## Code tour

### Prompts

Code excerpts leave out the Google-style docstrings; `...` marks where code was left out. `Evaluator._load_prompts` reads the Instruct **valid** file, never used for training, keeps only records that list required words (`require_words=True`), and drops prompts too long to leave room for `max_new_tokens`. [`config/eval_config.json`](../config/eval_config.json) asks for 200 prompts.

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
                       ctx=ctx)
        ...
```

`Evaluator.respond_and_score` resets the random generator before each model. If two models give the same probabilities, they draw the same tokens; any difference in their stories comes from the models, not from luck. Sampling uses temperature 0.8 and top-k 50, a little sharper than the RL runs (1.0).

### The metrics

[`alignment/evaluation/metrics.py`](../alignment/evaluation/metrics.py) `word_coverage` searches for each required word as a whole word, ignoring case:

```python
hits = [re.search(r"\b" + re.escape(w.lower()) + r"\b", text) is not None for w in words]
return sum(hits) / len(hits)
```

Running it on a small example:

```python
from alignment.evaluation.metrics import distinct_n, word_coverage

word_coverage('The Dog ran to the ball. A hotdog was there.', ['dog', 'Ball', 'run'])   # 0.6666666666666666
```

"Dog" and "ball" count; "hotdog" does not count as "dog" (whole words only), and "ran" does not count as "run" (no inflections). So coverage is a strict lower bound: a story that uses "running" for "run" is marked as missing it. Compare models with each other, not against 1.0.

`distinct_n` divides unique n-grams by all n-grams, over all stories together, splitting on spaces:

```python
distinct_n(['the cat sat on the mat'], 1)    # 0.8333333333333334  (5 unique words of 6)
distinct_n(['the cat the cat the cat'], 2)   # 0.4                 (2 unique pairs of 5)
```

### Output

`Evaluator.run` evaluates each checkpoint with `evaluate_model`, then `print_table` prints one row per model, `print_samples` prints the first `num_samples_to_print` (3) prompts with every model's story under it, and `Evaluator.save` writes everything to `eval_results.json`. A model whose checkpoint is missing is skipped with a `[skip]` line, so you can evaluate the SFT model alone before RL exists.

### Reading the samples side by side

The table tells you where to look; the samples tell you what happened. For each prompt, read the SFT story first, then PPO's and GRPO's, and ask:

- Are the required words there, and used in a sentence that makes sense, or just dropped in?
- Does the story follow the summary and the listed features (dialogue, a bad ending, a twist)?
- Does it end, or stop mid-sentence at the token limit?
- Does a phrase repeat, inside one story or across all of them? The same opening or closing line in every RL story is a classic sign of reward hacking.
- Is it better than the SFT story, or just different?

Three samples are not enough to judge a model, but they are enough to catch a broken one. To read more, raise `num_samples_to_print` in a copy of the config.

## Run it

The full models are not trained yet, so this uses **the tiny untrained stand-in checkpoints from Chapters 7 and 8, to show the pipeline runs; every number below is meaningless**. If you skipped those chapters, their "Run it" sections make the four files in about half a minute. The stand-in's context is 256 tokens, so the config copy uses 64 new tokens:

```bash
cd /Users/ishamrashik/Desktop/gemma3-ppo-rlhf
S=/private/tmp/claude-501/s/223957603998/scratchpad/g3_smoke
T=/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs
E=$T/09-evaluation
mkdir -p $E/config
.venv/bin/python - <<EOF
import json
c=json.load(open("config/eval_config.json")); c.update(max_new_tokens=64, out="$E/eval_results.json")
json.dump(c, open("$E/config/eval_config.json","w"), indent=2)
EOF
.venv/bin/python 08_evaluate.py --config $E/config/eval_config.json --model_config $S/config/model_config.json \
    --sft $T/07-ppo/sft_model.pt --ppo $T/07-ppo/ppo_policy.pt --grpo $T/08-grpo/grpo_policy.pt \
    --reward_model $T/07-ppo/reward_model.pt --limit 16 --device mps
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[data] 16 held-out prompts from data/instruct/TinyStories-Instruct-valid.txt
[done] sft: rm_score 0.231, word_coverage 0.021, eos_rate 0.000, mean_length 64.000, distinct_1 0.996, distinct_2 1.000
[done] ppo: rm_score 0.341, word_coverage 0.021, eos_rate 0.000, mean_length 64.000, distinct_1 0.991, distinct_2 1.000
[done] grpo: rm_score 0.257, word_coverage 0.021, eos_rate 0.000, mean_length 64.000, distinct_1 0.993, distinct_2 1.000

model        rm_score  word_coverage       eos_rate    mean_length     distinct_1     distinct_2
sft             0.231          0.021          0.000         64.000          0.996          1.000
ppo             0.341          0.021          0.000         64.000          0.991          1.000
grpo            0.257          0.021          0.000         64.000          0.993          1.000

===== sample 1 =====
Write a story.
Words: escape, war, tall
Features: Dialogue
Summary: Tom and Lily escape from a scary house and find a cozy tree house in the forest where they meet Ben, who invites them to stay with him.
Story:
--- sft:
uncont des'llourge 1988 culp expects moraleetarill bow predator't disease Simulator ke ...
--- ppo:
uncont des'llourge 1988 culp expects moraleeta centreMultipleAssociatedchip"""ok ...
--- grpo:
uncont des'llourge 1988 culp expects moraleetarill bow predator't disease Simulator ke ...
...
[saved] /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/09-evaluation/eval_results.json
```

The stories are random tokens, as expected from an untrained model, and every story runs to the 64-token limit (`eos_rate 0.000`). Two lessons still carry over to your real run.

**The same seed makes stories comparable.** In sample 1, the SFT and GRPO stories are identical token for token, and PPO's story starts the same way and then branches off: the RL runs moved the weights so little that most draws came out the same, until one draw differed. Samples 2 and 3 are identical for all three models. A check script (`/private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/09-evaluation/diff_check.py`) compared all 16 responses with the SFT model's:

```
ppo: 8/16 responses identical to SFT; first differing token in the others: [9, 46, 1, 19, 49, 2, 11, 21]
   RM score differences: [1.98, 0.0, 0.0, -1.54, -0.06, 0.0, 0.0, 1.0, -0.53, 1.91, 0.0, 0.0, 0.91, 0.0, 0.0, -1.91]
grpo: 13/16 responses identical to SFT; first differing token in the others: [1, 19, 49]
   RM score differences: [0.0, 0.0, 0.0, 0.0, -0.06, 0.0, 0.0, 1.0, -0.53, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

**A few prompts are noise.** Once a single draw differs, the rest of that story differs, and a single story's score moved by up to 1.98. With 16 prompts, the gaps between `0.231`, `0.341` and `0.257` in the table come from a handful of stories. That is why the shipped config uses 200 prompts, and why a small difference in `rm_score` on your real run means little unless the other columns and the samples agree.

## Experiments

1. **Greedy decoding.** A copy of the config with `"temperature": 0` (and a different `out`) gave, on the same stand-ins and prompts:

```
model        rm_score  word_coverage       eos_rate    mean_length     distinct_1     distinct_2
sft            -0.278          0.000          0.000         64.000          0.883          0.918
ppo             0.318          0.000          0.000         64.000          0.882          0.915
grpo           -0.311          0.000          0.000         64.000          0.876          0.917
```

`distinct_1` fell from 0.996 to 0.883 for the SFT model: always taking the most likely token repeats itself. Evaluate RL models with the same temperature you compare them at; a change of decoding settings moves distinct-n as much as a change of model.

2. **One model only.** Pass a path that does not exist for `--ppo` and `--grpo`. The script prints `[skip] ppo: no checkpoint at ...` and evaluates the SFT model alone. On the DGX, do this right after SFT and the reward model, so you have a baseline row before any RL runs.

## Exercises

1. A required word is "jump" and the story says "Tom jumped over the log." What does `word_coverage` count for that word, and why?
<details><summary>Answer</summary>

0 for that word; `word_coverage('Tom jumped over the log.', ['jump'])` returns `0.0`. The search is for the whole word "jump" (`\bjump\b`); "jumped" continues with "ed", so there is no word boundary after "jump". Inflections do not count, so coverage underestimates how well a story follows the prompt. It is still fair for comparing models, since every model is measured the same way.
</details>

2. Suppose that after PPO, compared with SFT, `rm_score` has doubled, `word_coverage` is unchanged, `eos_rate` has fallen by more than half and `mean_length` is close to `max_new_tokens`. Is this an improvement?
<details><summary>Answer</summary>

Probably not. Coverage is the same, but many stories now run to the token limit without ending. The reward model seems to reward length or something correlated with it. Read the samples to confirm, then try a larger `kl_coef` or fewer steps, and look at the reward model's held-out accuracy on truncated stories (Chapter 6).
</details>

3. Why does `Evaluator.respond_and_score` call `torch.manual_seed` inside the function rather than once at the start of the script?
<details><summary>Answer</summary>

So that every model starts sampling from the same random state. With one seed at the start, the PPO model would sample with the generator left over after the SFT model's draws, and its stories would differ from SFT's even if its weights were identical.
</details>

4. Why is `distinct_2` a better repetition check than `distinct_1` for children's stories?
<details><summary>Answer</summary>

Short, simple stories reuse common words ("the", "a", "was", the characters' names) all the time, so `distinct_1` is low even for good stories. Repeated word pairs are rarer in varied writing, so a drop in `distinct_2` points more clearly at repeated phrases.
</details>

## On this Mac / on the DGX

This Mac is fine for the tests, the stand-in runs and reading code. The real pipeline is meant for the DGX GB10 (NVIDIA Grace Blackwell, CUDA, unified memory, aarch64 Linux), where the code takes the original CUDA path: bf16 autocast with float32 master weights. For scale, pre-training on this Mac's M4 Max would take 68.5 h (42.0 h training + 26.5 h evaluation) and PPO about 4 h; your DGX numbers will be faster. Every result in the steps below comes from your own run.

### The complete checklist

**0. Get the code onto the DGX.** The repository has local changes (the fixes and the alignment stages), so copy this folder rather than cloning the original GitHub repository. For example, from the Mac:

```bash
rsync -a --exclude .venv --exclude data/instruct /Users/ishamrashik/Desktop/gemma3-ppo-rlhf/ <user>@<dgx-host>:~/gemma3-ppo-rlhf/
```

That also copies `data/processed_datasets/` (about 948 MB), which lets you skip step 3. Everything below runs from `~/gemma3-ppo-rlhf` on the DGX.

**1. Environment.**

```bash
cd ~/gemma3-ppo-rlhf
python3 -m venv .venv            # Python 3.12 or newer
source .venv/bin/activate
pip install --upgrade pip
# Install a CUDA build of PyTorch for aarch64 that supports Blackwell; take the current command from pytorch.org
pip install -r requirements.txt datasets transformers wandb
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

The last line must print `True` for CUDA and for bf16. W&B is optional: run `wandb login` if you want dashboards; otherwise every script writes a JSONL log to `data/models/`.

**2. Tests.**

```bash
python -m pytest -q -p no:cacheprovider tests
```

On this Mac: `90 passed in 36.14s`. The suite includes `test_full_alignment_pipeline_on_cpu`, which runs stages 04–08 end to end on a tiny random model. Do not start a long run until this passes on the DGX.

**3. Data (`01_data_preparation.py`).** Skip this if you copied `data/processed_datasets/`. Otherwise:

```bash
python 01_data_preparation.py
```

It downloads TinyStories and writes `data/processed_datasets/train.bin` and `validation.bin`. If both files already exist it prints `[data] ... already exist; delete them to prepare the data again` and does nothing, so delete old files made before the end-of-text fix (FIXES.md section 3). Check the result:

```bash
python -c "
import numpy as np
for split in ('train', 'validation'):
    a = np.memmap(f'data/processed_datasets/{split}.bin', dtype=np.uint16, mode='r')
    print(split, f'{len(a):,} tokens,', f'{int((a == 50256).sum()):,} end-of-text')
"
```

On this Mac's copy it prints:

```
train 473,992,236 tokens, 2,119,719 end-of-text
validation 4,765,918 tokens, 21,990 end-of-text
```

**4. Pre-training (`02_pre_training.py`), with resume.** Start it inside `tmux`, so it survives a closed SSH session:

```bash
tmux new -s pretrain
source .venv/bin/activate
python 02_pre_training.py 2>&1 | tee -a pretrain.log
# detach with Ctrl-b then d; reattach later with:  tmux attach -t pretrain
```

If you prefer `nohup`: `nohup python 02_pre_training.py >> pretrain.log 2>&1 &` and follow it with `tail -f pretrain.log`. It runs 150,000 micro-batches (4,688 optimizer updates of 8 × 512 × 32 = 131,072 tokens). Every 500 micro-batches it prints `Epoch N: train loss ..., val loss ...` and the learning rate, saves `data/models/best_model_params.pt` when the validation loss improves, and then saves the full state to `data/models/training_state.pt`. The first losses should be near 10.8 (ln 50,257, the loss of uniform guessing over the vocabulary) and fall quickly. The original repository reported a final validation loss of about 2.0 for its run, made before the fixes, so treat that only as a rough reference.

If the run stops for any reason, run the same command again. It prints `[resume] continuing at micro-batch N` and carries on. To start from scratch, delete `data/models/training_state.pt` first. After the run has finished, running the command again does not train again: it prints `[resume] the run already finished all 150000 micro-batches; delete data/models/training_state.pt to start over`.

**5. Check the pre-trained model (`03_inference.ipynb`).** Open the notebook in Jupyter or VS Code on the DGX (`pip install notebook` if needed) and run all cells. It loads `data/models/best_model_params.pt` and continues five story openings for 200 tokens. Expect simple, grammatical children's stories. The baseline `generate` does not stop at end-of-text, so after a story ends you may see `<|endoftext|>` followed by the start of an unrelated story; that is expected.

**6. Supervised fine-tuning (`04_sft.py`).**

```bash
python 04_sft.py
```

The first run downloads TinyStories-Instruct to `data/instruct/` (2.7 GB train, 27 MB valid). It prints `step 0: eval loss ... (pre-trained model, before SFT)`, trains one epoch over 20,000 examples at batch 16 (examples longer than 384 tokens are dropped), evaluates every 250 steps and saves `data/models/sft_model.pt`. The final line reports `(eval loss A, was B before SFT)`; A should be clearly lower than B.

**7. Reward model (`05_reward_model.py`).**

```bash
python 05_reward_model.py
```

It prints held-out accuracy before training (an untrained head scores around 0.5, chance) and every 500 steps, for all pairs and for each rejection type (`other_story`, `shuffled`, `truncated`), and saves `data/models/reward_model.pt`. Each type should end well above 0.5. A type that stays near 0.5 is a blind spot the RL stages may exploit.

**8. Baseline evaluation.** Before RL, get the SFT row:

```bash
python 08_evaluate.py --out data/models/eval_sft_only.json
```

PPO and GRPO checkpoints do not exist yet, so they are skipped. Read the three samples.

**9. PPO and GRPO (`06_ppo.py`, `07_grpo.py`).** Each first as a three-step smoke run, then the full run, each in its own `tmux` session:

```bash
python 06_ppo.py --max_steps 3 --limit 50 --out /tmp/ppo_smoke.pt
python 06_ppo.py
python 07_grpo.py --max_steps 3 --limit 50 --out /tmp/grpo_smoke.pt
python 07_grpo.py
```

The smoke runs still overwrite `data/models/ppo_log.jsonl` and `grpo_log.jsonl`, which the full runs then overwrite again. Both full runs read `sft_model.pt` and `reward_model.pt` and are independent, so you can run them one after the other, or together if memory allows. Each does 500 steps and saves every 50; neither can resume. What to watch is in Chapters 7 and 8: `reward` slowly up, `kl` slowly up from 0, `len` and `eos` close to the SFT model's, `group std` above 0 for GRPO.

**10. Final evaluation (`08_evaluate.py`).**

```bash
python 08_evaluate.py
```

200 held-out prompts, all three models, the table, three side-by-side samples, and `data/models/eval_results.json`. Read it with the reward-hacking table from "The idea". A good result has PPO and GRPO above SFT in `rm_score` with `word_coverage`, `eos_rate` and `distinct_2` no worse. If a policy is hacking, an earlier checkpoint may be better: copy one of the files saved every 50 steps before it is overwritten, or rerun with fewer `max_steps`.

**Where everything lands** (all in `data/models/`):

| File | Written by |
|---|---|
| `best_model_params.pt`, `training_state.pt`, `train_log.jsonl` | 02 pre-training |
| `sft_model.pt`, `sft_log.jsonl` | 04 SFT |
| `reward_model.pt`, `reward_log.jsonl` | 05 reward model |
| `ppo_policy.pt`, `ppo_log.jsonl` | 06 PPO |
| `grpo_policy.pt`, `grpo_log.jsonl` | 07 GRPO |
| `eval_results.json` | 08 evaluation |

The JSONL logs appear only when W&B is not configured.

## Recap

- Evaluate every model on the same held-out prompts, with the same seed and sampling settings, so differences come from the models.
- `rm_score` is what RL optimised, so it cannot be trusted alone; `word_coverage`, `eos_rate`, `mean_length` and `distinct_n` are measured without the reward model.
- Reward hacking looks like `rm_score` up while coverage, endings or diversity go down; confirm it by reading the side-by-side samples.
- Small evaluations are noisy: on the stand-in, one story's score moved by up to 1.98 when a single token changed; use the 200 shipped prompts.
- On the DGX: environment, tests, 01, 02 in `tmux` (rerun to resume), the notebook check, 04, 05, an SFT-only evaluation, 06 and 07, then 08.
- All checkpoints and logs land in `data/models/`.

This is the last chapter. Where you take the model next is up to you; some ideas follow.

## Where to go next

- **A KV cache for faster RL.** Sampling is about 94% of a PPO step because the baseline re-runs the whole sequence for every new token. Caching each layer's keys and values would make each new token cost one position instead of the whole sequence, and would make many more RL steps affordable. Add it in the alignment code (a cached version of `Gemma3Model.hidden_states` for [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) `generate` to call) so the baseline model stays untouched, and test it against `generate` with greedy decoding: the outputs must match exactly.
- **More SFT data.** SFT uses the first 20,000 records of the 2.7 GB Instruct train file. More examples, or a second epoch, should improve how well the model follows `Words:` and `Features:`; watch the SFT eval loss and the word coverage.
- **A better reward model.** The rejected stories are synthetic (another record's story, a truncated story, a shuffled one). Add rejection types for what RL actually exploits, for example stories missing a required word, stories that never end, or repeated phrases, built from your own policy's samples. Every blind spot you close is one less way to hack.
- **More PPO or GRPO steps.** 500 steps is a starting point. Run longer with checkpoints every 50 steps, evaluate several of them, and keep the one with the best balance of `rm_score` and the independent metrics.
- **Tune the KL strength.** Try `kl_coef` 0.02 and 0.1 and compare the evaluation tables. Too low invites hacking; too high and the policy barely leaves the SFT model.
- **Use the verifiable signal directly.** Word coverage needs no model. Adding it to the reward (for example, score plus a bonus per required word present) gives the policy something it cannot fake, and makes a good GRPO experiment.
