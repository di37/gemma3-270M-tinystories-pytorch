# Chapter 5 — Supervised fine-tuning

> You will turn the pre-trained story model into one that follows a short instruction, by training it on prompt and story pairs where only the story counts toward the loss.

**Time:** ~30 min reading, ~2 min running.  **Prerequisite:** [Chapter 4](04-inference.md).

## Why this matters

After pre-training, your model is a base model: a model trained only to continue text. It saw two million stories, each followed by `<|endoftext|>`, and nothing else. It has never seen a line like `Words: give, earthquake, gentle`, so it has no reason to use those words. Given such a header, it may continue the list, write an unrelated story, or copy the header's style.

Supervised fine-tuning (SFT) fixes that. SFT means you keep training with the same next-token loss, but on pairs of a prompt and the response you want, and you count the loss only on the response. After a few thousand examples, "a story that uses these words and then stops" becomes the most likely continuation of a prompt.

SFT is also the foundation for the rest of the tutorial. The SFT model becomes the reward model's backbone in [Chapter 6](06-reward-model.md), the starting policy in Chapters 7 and 8, and the frozen reference those RL stages must not drift too far from.

## The idea

### The data: TinyStoriesInstruct

TinyStoriesInstruct is a version of TinyStories in which each story comes with metadata: required words, story features (such as `Dialogue` or `BadEnding`), a one-sentence summary, and sometimes a random sentence taken from the story. The repo reads two plain-text files that are already in `data/instruct/`: `TinyStories-Instruct-train.txt` (2.7 GB) and `TinyStories-Instruct-valid.txt` (27 MB).

Records are separated by a line that reads `<|endoftext|>`. Inside a record, each field starts with a header. Here is record 8,941 of the train file (counting from 0), exactly as it appears in the file:

```
Random sentence: It was gentle.
Words: give, earthquake, gentle
Story: Once upon a time, there was a town. The town was on the ground. The ground was where we stand. One day, the ground shook. It was an earthquake. The earthquake was not strong. It was gentle. People were scared. But they were okay. The earthquake did not give any harm.
Summary: A gentle earthquake shook a town, causing fear but no harm.
<|endoftext|>
```

The format is not regular. Over the first 20,000 records of the train file, a short counting script found at least 15 different field orders. The most common is Summary then Story (2,435 records), but in many records the Summary comes after the story, for example Words, Story, Summary (1,012 records). 5,966 of those 20,000 records also carry a `Random sentence:` line. The very first record shows another quirk: the story starts on the line after `Story:`, following a blank line:

```
Features: Dialogue
Words: quit, oak, gloomy
Summary: Sara and Ben were playing in the park, but Sara wanted to go home because it was cold and dark. Ben convinced her to stay and play, but eventually agreed to go home and have hot cocoa.
Story: 

Sara and Ben were playing in the park. They liked to climb the big oak tree and pretend they were birds. ...
```

The parser, `parse_record` in [`alignment/data/instruct.py`](../alignment/data/instruct.py), handles all of this:

- Any line that starts with a known header (`Features`, `Words`, `Summary`, `Random sentence`, `Story`) begins a new field, so a `Summary:` after the story ends the story instead of becoming part of it.
- The story may start on the `Story:` line itself or on later lines; blank lines and paragraph breaks inside the story are kept.
- `Random sentence:` is recognised (so it never leaks into a story) but is not used in the prompt.
- If a field repeats, the first value wins. A record without a story is skipped.
- `iter_records` streams the 2.7 GB file line by line, so it never holds the whole file in memory.

Here are two real records after parsing, and the prompt built from the first one. Run this from the repo root:

```bash
.venv/bin/python - <<'EOF'
from alignment.data.instruct import load_records, format_prompt, format_response

path = "data/instruct/TinyStories-Instruct-train.txt"
quake = load_records(path, skip=8941, limit=1)[0]   # the 8,942nd record
pot = load_records(path, skip=5437, limit=1)[0]
print(quake)
print(pot)
print("-----")
print(format_prompt(quake))
print(repr(format_response(quake["story"])[-40:]))
EOF
```

```
{'words': ['give', 'earthquake', 'gentle'], 'features': [], 'summary': 'A gentle earthquake shook a town, causing fear but no harm.', 'story': 'Once upon a time, there was a town. The town was on the ground. The ground was where we stand. One day, the ground shook. It was an earthquake. The earthquake was not strong. It was gentle. People were scared. But they were okay. The earthquake did not give any harm.'}
{'words': ['load', 'pot', 'black'], 'features': [], 'summary': 'A man helped load a heavy black pot onto a truck and it drove away.', 'story': 'Once upon a time, there was a big black pot. The pot was very heavy and needed to be moved. So, a man came and helped load the pot onto a big truck. The truck drove away with the pot and the man waved goodbye. The end.'}
-----
Write a story.
Words: give, earthquake, gentle
Summary: A gentle earthquake shook a town, causing fear but no harm.
Story:
'uake did not give any harm.<|endoftext|>'
```

Record 5,437 is one of the records whose Summary comes after the story in the file. In both parsed records the summary is clean and the story contains no header text.

### The prompt template and the response

Every prompt uses one short template, built by `format_prompt`. It lists only the fields a record has, always in the same order: Words, Features, Summary. The first record of the train file has all three:

```
Write a story.
Words: quit, oak, gloomy
Features: Dialogue
Summary: Sara and Ben were playing in the park, but Sara wanted to go home because it was cold and dark. Ben convinced her to stay and play, but eventually agreed to go home and have hot cocoa.
Story:
```

The fixed order matters even though the raw data has no order: the model always finds the same field in the same place, and later stages build prompts the same way.

The response is a space, the story, and the end-of-text token: `" " + story + "<|endoftext|>"`. The leading space is there because GPT-2 tokens usually carry the space before a word (`" Once"` is one token), so the story begins the way words in the middle of text do. The end-of-text token is the part that teaches the model to stop. Pre-training already ended every story with token 50256 (FIXES.md section 3), so the model knows what that token means; SFT teaches it to emit the token after the requested story.

One trap: the tokenizer's `encode_ordinary` treats the text `<|endoftext|>` as ordinary characters. `encode_response` therefore appends the id 50256 directly:

```bash
.venv/bin/python - <<'EOF'
from alignment.data.instruct import encode_response, get_tokenizer

enc = get_tokenizer()
print(enc.encode_ordinary("<|endoftext|>"))      # the literal text, split into 7 ordinary pieces
print(encode_response(enc, "The end.")) # what the repo does instead
EOF
```

```
[27, 91, 437, 1659, 5239, 91, 29]
[383, 886, 13, 50256]
```

### Label masking

An SFT example is the prompt tokens followed by the response tokens. Next to it sits a list of labels of the same length. A label is the token the model should predict at that position, or `-100`, which tells `F.cross_entropy` to ignore the position (`-100` is its default `ignore_index`). The prompt gets `-100` because it is context you give the model, not text it should learn to write. Padding gets `-100` because it is not text at all.

Here is a real batch of two examples (records 8,941 and 5,437), collated the way training collates them:

```bash
.venv/bin/python - <<'EOF'
from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.sft import collate_sft, encode_examples

enc = get_tokenizer()
path = "data/instruct/TinyStories-Instruct-train.txt"
records = load_records(path, skip=8941, limit=1) + load_records(path, skip=5437, limit=1)
examples, dropped = encode_examples(enc, records, max_len=384)
ids, labels = collate_sft(examples)
print("batch", tuple(ids.shape), "| dropped", dropped)
for row, (x, y) in enumerate(examples):
    start = y.count(-100)                      # first response position
    print(f"row {row}: {len(x)} real tokens, prompt {start}, {int((labels[row] != -100).sum())} with a label")
    for t in [start - 2, start - 1, start, start + 1, *range(len(x) - 2, min(len(x) + 3, ids.shape[1]))]:
        print(f"  pos {t:2d}  id {int(ids[row, t]):5d}  label {int(labels[row, t]):5d}  {enc.decode([int(ids[row, t])])!r}")
EOF
```

```
batch (2, 95) | dropped 0
row 0: 95 real tokens, prompt 31, 64 with a label
  pos 29  id 11605  label  -100  'Story'
  pos 30  id    25  label  -100  ':'
  pos 31  id  4874  label  4874  ' Once'
  pos 32  id  2402  label  2402  ' upon'
  pos 93  id    13  label    13  '.'
  pos 94  id 50256  label 50256  '<|endoftext|>'
row 1: 89 real tokens, prompt 34, 55 with a label
  pos 32  id 11605  label  -100  'Story'
  pos 33  id    25  label  -100  ':'
  pos 34  id  4874  label  4874  ' Once'
  pos 35  id  2402  label  2402  ' upon'
  pos 87  id    13  label    13  '.'
  pos 88  id 50256  label 50256  '<|endoftext|>'
  pos 89  id 50256  label  -100  '<|endoftext|>'
  pos 90  id 50256  label  -100  '<|endoftext|>'
  pos 91  id 50256  label  -100  '<|endoftext|>'
```

Read it this way. The batch is as wide as the longest example (95 tokens). Row 1 is 6 tokens shorter, so `collate_sft` adds 6 padding tokens on the right, with label `-100`. In each row, the first labelled position is `" Once"`, right after `Story:`. The real end-of-text at position 88 has a label; the three padding positions after it, with the same id, do not. Only 64 of row 0's 95 positions and 55 of row 1's 89 positions count toward the loss.

The loss then shifts by one, as in pre-training: the logits at position t predict the label at position t+1. So the prediction made at `:` (position 30) is scored against `" Once"`, and the prediction made at the last `.` is scored against end-of-text.

### Why pad with end-of-text, and why mask by position

GPT-2's tokenizer has no padding token, so the repo pads with the end-of-text id, 50256 (`PAD_ID = EOS_ID` in [`alignment/data/instruct.py`](../alignment/data/instruct.py)). That is safe for the model: padding sits on the right, and causal attention means no real token ever looks at a later position, so a real token never sees the padding.

It is not safe for masking by token id. Row 1 above has id 50256 at positions 88, 89, 90 and 91; only the first is a real end-of-text. If you masked "every 50256", you would also mask the real end-of-text, and the model would never learn to stop. So the labels are built from positions: `build_sft_example` writes `-100` for the first `len(prompt)` positions, and `collate_sft` writes `-100` for every position past the example's own length. Exercise 3 shows what masking by id would lose.

### Drop, don't cut

`config/sft_config.json` sets `max_len` 384: a prompt plus story plus end-of-text must fit in 384 tokens. `build_sft_example` returns `None` for a longer example, and the example is dropped. Cutting it instead would remove the end of the story, including the end-of-text token, and teach the model that stories stop mid-sentence without ending. On the 20,000-record SFT slice, 1,492 examples (7.5%) are longer than 384 tokens and are dropped (see Experiments).

### Data slices

Every stage reads its own part of the files, so no stage is trained or judged on examples an earlier stage memorised:

| Stage | File | Records used |
|---|---|---|
| SFT training (this chapter) | train | 0 to 19,999 |
| SFT eval loss | valid | 0 to 499 |
| Reward model training ([Chapter 6](06-reward-model.md)) | train | 20,000 to 39,999 (`train_skip` 20,000) |
| Reward model held-out accuracy | valid | 0 to 599 |
| PPO and GRPO prompts (Chapters 7 and 8) | train | 40,000 to 44,999 (`prompt_skip` 40,000) |

`load_records(path, limit, skip)` gives these slices: it skips the first `skip` usable records and keeps the next `limit`.

### The training loop

The loop is a plain PyTorch loop, the same shape as pre-training but smaller:

- AdamW with `learning_rate` 3e-5, a third of pre-training's 1e-4. Small updates keep the language skills you paid for in pre-training. Weight decay 0.01, betas (0.9, 0.95), gradients clipped to norm 1.0.
- The same scheduler as pre-training ([`training/lr_schedule.py`](../training/lr_schedule.py)): linear warmup that starts at a third of the peak, then cosine decay to `min_lr` 3e-6. Warmup is `min(50, total_steps // 10)` steps, so a short smoke run still warms up and decays.
- Batches of 16 examples, shuffled with a fixed seed, one epoch. The last partial batch is skipped.
- Every 250 steps and at the end, the eval loss: the mean loss per response token over the 500 validation records (minus the ones too long), weighted by token count. Perplexity is `exp(eval loss)`. The script also measures the eval loss once before training (step 0), so you can see how much SFT changed.

## Code tour

[`alignment/data/instruct.py`](../alignment/data/instruct.py) holds everything about the dataset: `parse_record` and `iter_records` (described above), `load_records` (slices), `format_prompt` and `format_response` (the template), and `encode_prompt` and `encode_response` (token ids). `data_file` downloads the standard files from Hugging Face if they are missing and stops with an error for any other missing path.

[`alignment/data/sft.py`](../alignment/data/sft.py) turns records into training tensors. `build_sft_example` makes `(input_ids, labels)` or returns `None` for an over-long example. `encode_examples` applies it to a list of records and reports how many were dropped. `collate_sft` right-pads a batch, `iterate_batches` yields shuffled batches, and `count_response_tokens` counts the positions the loss averages over. The loss is short (its docstring is left out here):

```python
def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.size(-1)), shifted_labels.reshape(-1),
                           ignore_index=IGNORE_INDEX)
```

`logits[:, :-1]` drops the last position (it has nothing to predict) and `labels[:, 1:]` drops the first label (nothing predicts it). In pre-training the batcher already returns targets shifted by one; here the labels line up with the inputs, so the loss does the shift. `.float()` computes the log-softmax in float32 even when the forward pass ran under bf16 autocast. The model is only asked for logits; `Gemma3Model.forward(x, targets)` is not used for the loss.

[`04_sft.py`](../04_sft.py) is a thin entry point: `SFTTrainer.from_args(parse_stage_args("sft", ...)).fit()`. The work happens in two classes:

- `BaseTrainer` in [`alignment/trainers/base.py`](../alignment/trainers/base.py) is shared by SFT, the reward model, PPO and GRPO. `from_args` loads the config, resolves the runtime (printing the `[runtime]` line) and seeds the random generators, then calls the stage's constructor. `fit` runs `before_training`, opens the `RunLogger`, runs `train` and then `after_training`. `train` is the step loop: `train_step`, log, a progress line on step 1 and every `print_every` steps, and `evaluate_during_training` every `eval_interval` steps and at the end. `adamw_with_schedule` builds AdamW (betas 0.9, 0.95) and the warmup-then-cosine schedule with the warmup capped at a tenth of the run.
- `SFTTrainer` in [`alignment/trainers/sft.py`](../alignment/trainers/sft.py) fills in the SFT parts. Its constructor loads the pre-trained model, prints the `[model]` line, sets `max_len` to `min(384, context_length)` (so a model with a short context still works) and calls `_load_examples`, which reads and encodes both slices and prints the `[data]` line. `evaluate` computes the token-weighted eval loss, and `before_training` prints it as step 0. `train_step` is one forward pass under `runtime.autocast()`, `sft_loss`, backward, gradient clipping, an optimizer step and a scheduler step. `after_training` saves the checkpoint.

[`alignment/cli.py`](../alignment/cli.py) defines every flag of scripts 04 to 08 once. `base_parser` adds the common flags (`--config`, `--model_config`, `--device`, `--max_steps`, `--limit`), `STAGE_ARGS` lists each stage's own paths (`--init`, `--out`, `--train_file`, `--valid_file` for SFT), and `capped` applies `--limit` and `--max_steps`. `load_stage` reads the stage config with `load_json_config` from [`core/config.py`](../core/config.py), which drops the `_notes` keys.

`Runtime` in [`core/runtime.py`](../core/runtime.py) is the precision policy, shared with pre-training. `Runtime.resolve` picks CUDA, then the Apple GPU (`mps`), then the CPU; weights stay float32, and `autocast()` wraps GPU forward passes in bf16 autocast (and does nothing on the CPU). `describe()` is the `[runtime]` line.

[`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) loads and saves models. `load_pretrained` reads the bare state dict that pre-training saved (`data/models/best_model_params.pt`) together with `config/model_config.json`. `save_lm` writes the SFT checkpoint as a dictionary, `{"model": state_dict, "model_config": {...}}` plus the eval history, so later stages rebuild the right shape without being told the config. It writes through `atomic_torch_save` in [`core/io.py`](../core/io.py), which saves to a temporary file and renames it, so a crash never leaves a half-written checkpoint.

The tests in [`tests/test_alignment_data.py`](../tests/test_alignment_data.py) pin down this behaviour: parsing with the Summary after the story, the fixed prompt order, the response ending in exactly one 50256, `-100` on prompt and padding, dropping over-long examples, and `sft_loss` counting only response tokens. Run them with:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_alignment_data.py
```

```
.............                                                            [100%]
13 passed in 2.85s
```

## Run it

The 270M model is not pre-trained yet, so here you run SFT on a tiny untrained stand-in model, to show the pipeline runs; its numbers mean nothing. The stand-in is a 2-layer Gemma 3 with 64-wide embeddings and a 256-token context (6.5M parameters, almost all of them in the vocabulary embedding and output layer). Its loss is about 10.8, which is ln 50,257: it guesses uniformly over the vocabulary.

All commands run from the repo root and call `.venv/bin/python` directly, as in Chapter 0. First set three folders: a scratch folder outside the repo, the stand-in model, and the folder for this chapter's outputs. Writing outputs there keeps the repo's `data/models/` clean for your real run.

```bash
export SCRATCH=/private/tmp/claude-501/s/223957603998/scratchpad
export STANDIN=$SCRATCH/g3_smoke
export RUN=$SCRATCH/g3_tutorial_runs/05-sft
```

There is no command-line flag for the log file; the config's `log_path` decides it, and it points into `data/models/`. So make a copy of the config with the log in your run folder:

```bash
.venv/bin/python -c "
import json, sys
cfg = json.load(open('config/sft_config.json'))
cfg['log_path'] = sys.argv[1] + '/sft_log.jsonl'
json.dump(cfg, open(sys.argv[1] + '/sft_config.json', 'w'), indent=2)
" $RUN
```

Now run 30 steps on at most 2,000 training records (and at most 500 eval records, the config's own cap):

```bash
.venv/bin/python 04_sft.py --config $RUN/sft_config.json --model_config $STANDIN/config/model_config.json \
    --init $STANDIN/data/models/best_model_params.pt --out $RUN/sft_model.pt --limit 2000 --max_steps 30
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[model] 6.5M parameters from /private/tmp/claude-501/s/223957603998/scratchpad/g3_smoke/data/models/best_model_params.pt
[data] train 1275 examples (725 longer than 256 tokens dropped), eval 336 (164 dropped)
step 0: eval loss 10.8265 (pre-trained model, before SFT)
[logger] W&B not configured; logging to /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/05-sft/sft_log.jsonl
step 1/30 | loss 10.8253 | lr 1.67e-05 | grad_norm 0.38 | 14,993 tokens/s
step 10/30 | loss 10.8076 | lr 2.58e-05 | grad_norm 0.39 | 19,363 tokens/s
step 20/30 | loss 10.7716 | lr 1.12e-05 | grad_norm 0.39 | 23,831 tokens/s
step 30/30 | loss 10.8096 | lr 3.00e-06 | grad_norm 0.37 | 25,870 tokens/s
step 30: eval loss 10.8044 (perplexity 49236.08)
[saved] /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/05-sft/sft_model.pt (eval loss 10.8044, was 10.8265 before SFT)
```

It took about 11 seconds. What each line tells you:

- `[runtime]`: the Apple GPU was picked automatically, with bf16 autocast over float32 weights.
- `[data]`: the stand-in's context is 256 tokens, so `max_len` became 256 and many more examples were dropped than the 384-token limit would drop. On the full model this line will differ (see below).
- `step 0`: the eval loss before any SFT, your baseline for comparison.
- The `lr` column is the learning rate after the scheduler's step, that is, the one the next step will use. It rises during the 3 warmup steps, peaks at 3e-5, and falls to `min_lr` 3e-6 by the last step.
- `tokens/s` counts real tokens (prompt and response, not padding) per second since the start.
- `grad_norm` is the gradient norm before clipping; values above 1.0 get scaled down.

The losses stay near 10.8 because the stand-in knows nothing. With your pre-trained model, the numbers will mean something.

Look inside the checkpoint the run wrote:

```bash
.venv/bin/python - <<'EOF'
import os, torch
from alignment.models.checkpoints import load_lm

path = os.environ["RUN"] + "/sft_model.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=True)
print(sorted(ckpt))
print({k: ckpt["model_config"][k] for k in ("n_layers", "emb_dim", "context_length", "dtype")})
print(ckpt["eval_loss_before"], ckpt["eval_history"], ckpt["steps"])
model, model_config, _ = load_lm(path)
print(type(model).__name__, sum(p.numel() for p in model.parameters()))
EOF
```

```
['eval_history', 'eval_loss', 'eval_loss_before', 'model', 'model_config', 'steps']
{'n_layers': 2, 'emb_dim': 64, 'context_length': 256, 'dtype': 'float32'}
10.826491687789003 [{'step': 30, 'eval_loss': 10.804381878525637}] 30
Gemma3Model 6503168
```

`load_lm` rebuilt the right model shape from the checkpoint's own `model_config`, with no config file passed. The `dtype` is recorded as float32, the master-weight precision.

### The full run on the DGX

Once Chapter 3's pre-training has written `data/models/best_model_params.pt`, the full SFT run is the script with its defaults:

```bash
python 04_sft.py
```

That is the same as `python 04_sft.py --config config/sft_config.json --model_config config/model_config.json --init data/models/best_model_params.pt --out data/models/sft_model.pt --device auto`. The data loading is deterministic, so you can know the first lines in advance. With `max_len` 384 the `[data]` line will read `train 18508 examples (1492 longer than 384 tokens dropped), eval 490 (10 dropped)`, and the run will have 18,508 // 16 = 1,156 steps, with eval losses at steps 250, 500, 750, 1,000 and 1,156. Logging goes to W&B if you are logged in there, otherwise to `data/models/sft_log.jsonl`.

What to watch, qualitatively. The step 0 eval loss is the pre-trained model's loss on the stories given the prompt; it should already be far below 10.8, because the model already writes TinyStories. SFT should bring the eval loss down from there; most of the gain comes from learning to use the prompt, so expect a modest drop rather than a dramatic one. The eval loss should not rise across the run; if it does, the learning rate is too high for one epoch. The real test is in samples, which [Chapter 9](09-evaluation.md) measures: does the story use the required words, follow the summary, and end with end-of-text? Your own run produces the numbers; this tutorial does not have them.

## Experiments

1. How many examples does each `max_len` keep? This runs in a few seconds and needs no model:

```bash
.venv/bin/python - <<'EOF'
from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.sft import encode_examples

records = load_records("data/instruct/TinyStories-Instruct-train.txt", limit=20000)   # the SFT slice
for max_len in (256, 384, 512):
    kept, dropped = encode_examples(get_tokenizer(), records, max_len)
    print(f"max_len {max_len}: kept {len(kept):,}, dropped {dropped:,} -> {len(kept) // 16:,} steps at batch 16")
EOF
```

```
max_len 256: kept 13,472, dropped 6,528 -> 842 steps at batch 16
max_len 384: kept 18,508, dropped 1,492 -> 1,156 steps at batch 16
max_len 512: kept 19,357, dropped 643 -> 1,209 steps at batch 16
```

256 would throw away a third of the data, and the dropped ones are the longest stories, so the model would learn that stories are short. 512 keeps almost everything for 5% more steps, but RLHF later generates up to 256 new tokens after the prompt, and pre-training used a 512-token block, so 384 leaves room.

2. Train on the prompt too. In a copy of `alignment/data/sft.py` in your own branch, make `build_sft_example` return `labels = input_ids`. On the DGX, compare samples. The model now also learns to write prompts, so it may start writing `Words:` lines inside its stories.

3. Change the learning rate. Copy the config, set `learning_rate` to 1e-4 (pre-training's rate) and compare the eval loss curve and samples with the 3e-5 run. Watch whether the step 250 eval loss is better but the stories become less varied.

## Exercises

1. In the collated batch above, row 1 has 55 labelled positions. How many terms does `sft_loss` average over for that row, and which positions make the predictions?

<details><summary>Answer</summary>

55. The labels at positions 34 to 88 (`" Once"` through the real end-of-text) are not `-100`. After the shift, the logits at positions 33 to 87 predict them, starting with the prediction made at `:`. Position 0's label is never used, and padding positions 89 to 94 carry `-100`.

</details>

2. Why does `encode_response` append 50256 instead of encoding the string `"<|endoftext|>"`?

<details><summary>Answer</summary>

`encode_ordinary` treats the string as plain characters and splits it into 7 tokens, `[27, 91, 437, 1659, 5239, 91, 29]`. The model would learn to type those characters, not to emit the single end-of-text token that pre-training used and that generation stops on.

</details>

3. Suppose you built the labels by masking every token whose id is 50256. What changes in the batch above?

<details><summary>Answer</summary>

Every real end-of-text label disappears, so the model is never trained to stop. Running it on the same two records:

```bash
.venv/bin/python - <<'EOF'
from alignment.data.instruct import PAD_ID, get_tokenizer, load_records
from alignment.data.sft import collate_sft, encode_examples

path = "data/instruct/TinyStories-Instruct-train.txt"
records = load_records(path, skip=8941, limit=1) + load_records(path, skip=5437, limit=1)
ids, labels = collate_sft(encode_examples(get_tokenizer(), records, 384)[0])
by_id = labels.clone()
by_id[ids == PAD_ID] = -100                    # the WRONG way: mask every 50256
for name, lab in (("by position", labels), ("by id", by_id)):
    print(name, "| labelled per row", (lab != -100).sum(1).tolist(), "| end-of-text labels", int((lab == PAD_ID).sum()))
EOF
```

```
by position | labelled per row [64, 55] | end-of-text labels 2
by id | labelled per row [63, 54] | end-of-text labels 0
```

</details>

4. A record has only a Summary and a Story. What prompt does `format_prompt` build?

<details><summary>Answer</summary>

`"Write a story.\nSummary: <the summary>\nStory:"`. Missing fields are left out; the ones present keep the fixed order Words, Features, Summary.

</details>

5. Why does the reward model read its training records from 20,000 onward instead of reusing the SFT records?

<details><summary>Answer</summary>

The SFT model has been trained on records 0 to 19,999 and may have memorised some of those stories. The reward model starts from the SFT model, so on those records it could tell the real story from a damaged one by memory instead of by judging the text. Fresh records force it to learn the general signal.

</details>

## On this Mac / on the DGX

To measure SFT speed at full size on this Mac (an Apple M4 Max), I saved a randomly initialised 164.7M-parameter model and ran 20 SFT steps on it. Random weights give meaningless losses but realistic speed:

```bash
mkdir -p $RUN/speed
.venv/bin/python -c "
import sys, torch
from alignment.models.checkpoints import build_lm
from core.config import load_model_config
torch.manual_seed(0)
m = build_lm(load_model_config('config/model_config.json'))
print(sum(p.numel() for p in m.parameters())/1e6)
torch.save(m.state_dict(), sys.argv[1] + '/random_270m.pt')
" $RUN/speed
```

With a config copy whose `log_path` pointed into `$RUN/speed`:

```bash
.venv/bin/python 04_sft.py --config $RUN/speed/sft_config.json --init $RUN/speed/random_270m.pt \
    --out $RUN/speed/sft_speed.pt --limit 1200 --max_steps 20
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[model] 164.7M parameters from /private/tmp/claude-501/s/223957603998/scratchpad/g3_tutorial_runs/05-sft/speed/random_270m.pt
[data] train 1030 examples (170 longer than 384 tokens dropped), eval 490 (10 dropped)
step 0: eval loss 10.9795 (pre-trained model, before SFT)
...
step 10/20 | loss 10.4185 | lr 1.88e-05 | grad_norm 1.22 | 2,233 tokens/s
step 20/20 | loss 10.1032 | lr 3.00e-06 | grad_norm 1.34 | 1,727 tokens/s
step 20: eval loss 10.1509 (perplexity 25615.37)
```

The rate depends on what else is using the GPU: an earlier run of the same command reached 2,281 tokens/s at step 20, this one 1,727. The 18,508 kept SFT examples hold 4,326,872 tokens, so at 1,700 to 2,300 tokens/s a full run is about 30 to 45 minutes of training steps on this Mac, plus five evaluations. A full SFT run is practical here too. Your DGX numbers will be faster. On the DGX the code takes the CUDA path with the same precision policy: bf16 autocast, float32 master weights.

Three practical notes:

- Small `--limit` runs drop more than you might expect. The first records of the train file are unusually long: in a 200-record run at full size, 141 of 200 were longer than 384 tokens, which left 59 examples and only 3 steps. Over all 20,000 records, only 7.5% are dropped.
- `RunLogger` in [`core/run_logger.py`](../core/run_logger.py) opens the log file fresh (mode `"w"`) at the start of every run, at the config's `log_path`. A quick smoke run with the shipped config overwrites `data/models/sft_log.jsonl` from your real run. Use a config copy for experiments, as in Run it.
- `--device auto` is the default: CUDA on the DGX, the Apple GPU here. Pass `--device cpu` to force the CPU.

## Recap

- A base model continues text; SFT trains it on prompt and response pairs so that following the prompt becomes the likely continuation.
- TinyStoriesInstruct records have fields in varying order; `parse_record` treats every header as a field boundary, keeps paragraph breaks and drops `Random sentence:`.
- The prompt is a fixed template (`Write a story.`, Words, Features, Summary, `Story:`); the response is a space, the story and the single token 50256.
- Labels are `-100` on the prompt and the padding, so the loss covers the story and its end-of-text only. Because padding uses the same id 50256, masks go by position, never by id.
- Over-long examples are dropped, not cut, so every trained story keeps its ending.
- SFT uses records 0 to 19,999 of the train file, the reward model 20,000 to 39,999, and the RL prompts 40,000 to 44,999.
- The SFT checkpoint is `{"model": state_dict, "model_config": {...}}` plus its eval history, so later stages rebuild the model from the file alone.

Next: [Chapter 6 — The reward model](06-reward-model.md).
