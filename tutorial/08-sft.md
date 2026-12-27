# Chapter 8 — Supervised fine-tuning

> You will turn your pre-trained story model into one that follows a short instruction, by training it on prompt and story pairs where only the story counts toward the loss.

**Time:** ~40 min reading, ~10 min running (small preset on an Apple GPU), plus, the first time, the 2.7 GB Instruct download (180 s on a fast connection).  **Needs:** Chapter 4 outputs (`runs/tutorial/$SIZE/pretrain/best_model_params.pt`).

## Why this matters

After pre-training, your model is a base model: a model trained only to continue text. In [Chapter 4](04-pre-training.md) it read stories, each followed by `<|endoftext|>`, and nothing else. It has never seen a line like `Words: give, earthquake, gentle`, so it has no reason to use those words. Given such a header, it may continue the list, write an unrelated story, or start in the middle of a conversation. You will see exactly that below.

Supervised fine-tuning (SFT) fixes this. SFT means you keep training with the same next-token loss, but on pairs of a prompt and the response you want, and you count the loss only on the response. After a few thousand examples, "a story that fits these words and this summary, and then stops" becomes the most likely continuation of a prompt.

SFT is also the base of everything after it. The SFT model becomes the reward model's backbone in [Chapter 9](09-reward-model.md), the starting policy of PPO and GRPO in [Chapter 10](10-ppo.md) and [Chapter 11](11-grpo.md), and the frozen reference those RL stages must not drift too far from.

## The idea

### The data: TinyStoriesInstruct

TinyStoriesInstruct is a version of TinyStories in which each story comes with metadata: required words, story features (such as `Dialogue` or `BadEnding`), a one-sentence summary, and sometimes a random sentence taken from the story. The repo reads two plain-text files in `data/instruct/`: `TinyStories-Instruct-train.txt` (2.7 GB) and `TinyStories-Instruct-valid.txt` (27 MB). Every alignment script downloads them on first use; to look at the data before you train anything, download them now (once, from the repository root):

```bash
.venv/bin/python tutorial/code/sft/get_instruct_data.py
```

```
train: data/instruct/TinyStories-Instruct-train.txt (2,663.4 MB)
valid: data/instruct/TinyStories-Instruct-valid.txt (26.9 MB)
```

Records are separated by a line that reads `<|endoftext|>`. Inside a record, each field starts with a header. Here is record 8,941 of the train file (counting from 0), exactly as it appears in the file:

```bash
.venv/bin/python tutorial/code/sft/raw_record.py
```

```
Random sentence: It was gentle.
Words: give, earthquake, gentle
Story: Once upon a time, there was a town. The town was on the ground. The ground was where we stand. One day, the ground shook. It was an earthquake. The earthquake was not strong. It was gentle. People were scared. But they were okay. The earthquake did not give any harm.
Summary: A gentle earthquake shook a town, causing fear but no harm.
<|endoftext|>
```

The format is not regular. [`field_orders.py`](code/sft/field_orders.py) counts the order of the headers in the first 20,000 records:

```bash
.venv/bin/python tutorial/code/sft/field_orders.py --top 6
```

```
65 different field orders in 20000 records
  2435  Summary -> Story  (first at record 62)
  1163  Summary -> Words -> Story  (first at record 21)
  1140  Words -> Summary -> Story  (first at record 5)
  1012  Words -> Story -> Summary  (first at record 4)
   980  Story -> Summary  (first at record 179)
   867  Words -> Features -> Story -> Summary  (first at record 41)
records with a Random sentence line: 5966; without a Story line: 0
```

In many records the summary comes after the story, and almost a third carry a `Random sentence:` line. The very first record of the file shows one more quirk: its story starts on the line after `Story:`, after a blank line.

The parser, `parse_record` in [`alignment/data/instruct.py`](../alignment/data/instruct.py), handles all of this:

- Any line that starts with a known header (`Features`, `Words`, `Summary`, `Random sentence`, `Story`) begins a new field, so a `Summary:` after the story ends the story instead of becoming part of it.
- The story may start on the `Story:` line itself or on later lines; blank lines and paragraph breaks inside the story are kept.
- `Random sentence:` is recognised (so it never leaks into a story) but is not used in the prompt.
- If a field repeats, the first value wins. A record without a story is skipped.
- `iter_records` streams the 2.7 GB file line by line, so it never holds the whole file in memory.

### The prompt template and the response

Every prompt uses one short template, built by `format_prompt`. It lists only the fields a record has, always in the same order: Words, Features, Summary. Here are two parsed records (8,941 and 5,437; the second also has its summary after the story in the file), the prompt built from the first, and the last characters of its response:

```bash
.venv/bin/python tutorial/code/sft/records_and_prompt.py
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
-----
[27, 91, 437, 1659, 5239, 91, 29]
[383, 886, 13, 50256]
```

In both parsed records the summary is clean and the story contains no header text, and the random sentence is gone. The fixed field order matters even though the raw data has no order: the model always finds the same field in the same place, and the later stages and `sample.py --instruction` build prompts the same way.

The response is a space, the story, and the end-of-text token: `" " + story + "<|endoftext|>"`. The leading space is there because GPT-2 tokens usually carry the space before a word (`" Once"` is one token), so the story begins the way words in the middle of text do. The end-of-text token is the part that teaches the model to stop. Pre-training already ended every story with token 50256 ([FIXES.md](../FIXES.md) section 3), so the model knows what that token means; SFT teaches it to emit the token after the requested story.

The last two lines show a trap. The tokenizer's `encode_ordinary` treats the text `<|endoftext|>` as ordinary characters and splits it into 7 pieces. `encode_response` therefore appends the id 50256 directly: `" The end."` becomes `[383, 886, 13, 50256]`.

### Label masking

An SFT example is the prompt tokens followed by the response tokens. Next to it sits a list of labels of the same length. A label is the token the model should predict at that position, or `-100`, which tells `F.cross_entropy` to ignore the position (`-100` is its default `ignore_index`). The prompt gets `-100` because it is context you give the model, not text it should learn to write. Padding gets `-100` because it is not text at all.

**Figure:** How one Instruct record becomes the loss of one SFT example

```mermaid
flowchart LR
    R["Raw record<br/>fields in any order"] --> P["parse_record<br/>words, features, summary, story"]
    P --> FP["format_prompt<br/>Write a story. … Story:"]
    P --> FR["encode_response<br/>space + story + id 50256"]
    FP --> E["build_sft_example<br/>labels -100 on the prompt"]
    FR --> E
    E --> C["collate_sft<br/>right-pad with 50256, labels -100"]
    C --> M["Gemma3Model<br/>logits"]
    M --> L["sft_loss<br/>shift by one, ignore -100"]
```

Here is a real batch of two examples (records 8,941 and 5,437), collated the way training collates them:

```bash
.venv/bin/python tutorial/code/sft/collate_demo.py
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

Read it this way. The batch is as wide as the longest example (95 tokens). Row 1 is 6 tokens shorter, so `collate_sft` adds 6 padding tokens on the right, with label `-100` (the script prints the first three). In each row, the first labelled position is `" Once"`, right after `Story:`. The real end-of-text at position 88 has a label; the padding positions after it, with the same id, do not. Only 64 of row 0's 95 positions and 55 of row 1's 89 positions count toward the loss.

The loss then shifts by one, as in pre-training: the logits at position t predict the label at position t+1. So the prediction made at `:` (position 30) is scored against `" Once"`, and the prediction made at the last `.` is scored against end-of-text.

### Why pad with end-of-text, and why mask by position

GPT-2's tokenizer has no padding token, so the repo pads with the end-of-text id, 50256 (`PAD_ID = EOS_ID` in [`alignment/data/instruct.py`](../alignment/data/instruct.py)). That is safe for the model: padding sits on the right, and the causal mask means no real token ever looks at a later position, so a real token never sees the padding.

It is not safe for masking by token id. Row 1 above has id 50256 at positions 88 to 94; only the first is a real end-of-text. If you masked "every 50256", you would also mask the real end-of-text, and the model would never learn to stop. So the labels are built from positions: `build_sft_example` writes `-100` for the first `len(prompt)` positions, and `collate_sft` writes `-100` for every position past the example's own length. Exercise 3 measures what masking by id would lose.

### Drop, don't cut

The small and full presets set `max_len` to 384: a prompt plus story plus end-of-text must fit in 384 tokens (the tiny preset uses 256). `build_sft_example` returns `None` for a longer example, and the example is dropped. Cutting it instead would remove the end of the story, including the end-of-text token, and teach the model that stories stop mid-sentence. On the 20,000-record SFT slice, 1,492 examples (7.5%) are longer than 384 tokens and are dropped (Experiment 2 counts other limits).

### Data slices

Every stage reads its own part of the files, so no stage is trained or judged on examples an earlier stage memorised. `load_records(path, limit, skip)` gives these slices: it skips the first `skip` usable records and keeps the next `limit`.

**Table:** Which Instruct records each stage of the chain reads (small preset; tiny reads fewer, full reads 20,000 reward pairs and 5,000 prompts)

| Stage | File | Records used |
|---|---|---|
| SFT training (this chapter) | train | 0 to 19,999 (`num_train_examples`) |
| SFT eval loss, exact match and token F1 | valid | 0 to 499 (`num_eval_examples`) |
| Reward model training ([Chapter 9](09-reward-model.md)) | train | 20,000 to 29,999 (`train_skip` 20,000, `num_train_pairs` 10,000) |
| Reward model held-out accuracy | valid | 0 to 599 (`num_eval_pairs`) |
| PPO and GRPO prompts (Chapters 10 and 11) | train | 40,000 to 40,999 (`prompt_skip` 40,000, `num_prompts` 1,000) |

### The training loop

The loop is a plain PyTorch loop, the same shape as pre-training but shorter:

- AdamW with the config's `learning_rate`, weight decay 0.01, betas (0.9, 0.95), and gradients clipped to norm 1.0. The full preset uses 3e-5, a third of pre-training's 1e-4: small updates keep the language skills you paid for in pre-training. The tiny and small presets use 10 times the shipped rates (3e-4) so that a short run on a small model shows visible change.
- The same scheduler as pre-training ([`training/lr_schedule.py`](../training/lr_schedule.py)): linear warmup that starts at a third of the peak, then cosine decay to `min_lr`. Warmup is `min(warmup_steps, total_steps // 10)` steps, so a short run still warms up and decays.
- Batches of 16 examples, shuffled with a fixed seed, one epoch. The last partial batch is skipped.
- Every `eval_interval` steps and at the end, the eval loss: the mean loss per response token over the held-out examples, weighted by token count. Perplexity is `exp(eval loss)`. The script also measures the eval loss once before training (step 0), so you can see how much SFT changed.

### Two options: a length curriculum, and exact match and token F1

The SFT config has three optional keys. Leave them as shipped and training is exactly the loop above.

`"curriculum"` decides the order of the batches. `null` or `"none"` is the default fresh shuffle. `"length"` is a curriculum: an order of training examples chosen to go from easy to hard, here from the shortest sequence to the longest, the same order every epoch. The idea is that short stories are easier, so the model learns the format on them first. Whether it helps is an empirical question, and Experiment 1 tests it. The whole option is a few lines in `curriculum_batches` in [`alignment/data/sft.py`](../alignment/data/sft.py):

```python
    check_curriculum(curriculum)
    if curriculum in (None, "none"):
        return iterate_batches(examples, batch_size, seed, epochs)
    ordered = sorted(examples, key=lambda ex: len(ex[0]))
    starts = range(0, len(ordered) - batch_size + 1, batch_size)
    return (ordered[s:s + batch_size] for _ in range(epochs) for s in starts)
```

`"eval_generate_n"` (default 0, off) asks every evaluation to also generate: the first `eval_generate_n` held-out prompts are fed to the model, it decodes greedily (always the most likely token, temperature 0) for at most `"eval_max_new_tokens"` tokens (default 128), and the text is compared with the gold story by two scores from [`alignment/evaluation/metrics.py`](../alignment/evaluation/metrics.py):

- Exact match: 1 if the two texts are equal after normalisation, else 0. Normalisation (the SQuAD convention) lowercases, deletes punctuation and the articles "a", "an", "the", and collapses whitespace.
- Token F1: the overlap of the two normalised texts as bags of words. Precision is the share of generated words that also appear in the gold story, recall the share of gold words that appear in the generation (each word counted at most as often as it occurs in both), and F1 is their harmonic mean `2PR / (P + R)`.

Both come from question answering, where a gold answer is a few words. For a 150-word story, exact match is essentially always 0, and token F1 rewards a story that reuses the gold story's words, such as the names and objects from the summary. Treat them as a cheap, deterministic signal that the model follows the prompt more closely, not as a quality score. Greedy decoding uses no random numbers, so the scores do not disturb the training run's random state.

## Code tour

[`alignment/data/instruct.py`](../alignment/data/instruct.py) holds everything about the dataset: `parse_record` and `iter_records` (described above), `load_records` (slices), `format_prompt` and `format_response` (the template), and `encode_prompt` and `encode_response` (token ids). `data_file` downloads the standard files from Hugging Face if they are missing and stops with an error for any other missing path.

[`alignment/data/sft.py`](../alignment/data/sft.py) turns records into training tensors. `build_sft_example` makes `(input_ids, labels)` or returns `None` for an over-long example, and `split_example` is its inverse (prompt and gold response, used by the generation scores). `encode_examples` applies it to a list of records and reports how many were dropped. `collate_sft` right-pads a batch, `iterate_batches` and `curriculum_batches` yield batches, and `count_response_tokens` counts the positions the loss averages over. The loss is short (docstring left out):

```python
def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    return F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.size(-1)), shifted_labels.reshape(-1),
                           ignore_index=IGNORE_INDEX)
```

`logits[:, :-1]` drops the last position (it has nothing to predict) and `labels[:, 1:]` drops the first label (nothing predicts it). In pre-training the batcher already returns targets shifted by one; here the labels line up with the inputs, so the loss does the shift. `.float()` computes the log-softmax in float32 even when the forward pass ran under bf16 autocast.

[`04_sft.py`](../04_sft.py) is a thin entry point: `SFTTrainer.from_args(parse_stage_args("sft", ...)).fit()`. The work happens in two classes:

- `BaseTrainer` in [`alignment/trainers/base.py`](../alignment/trainers/base.py) is shared by SFT, the reward model, PPO and GRPO. `from_args` loads the config, resolves the runtime (printing the `[runtime]` line) and seeds the random generators, then calls the stage's constructor. `fit` runs `before_training`, opens the `RunLogger`, runs `train` and then `after_training`. `train` is the step loop: `train_step`, log, a progress line on step 1 and every 10 steps, and `evaluate_during_training` every `eval_interval` steps and at the end. `adamw_with_schedule` builds AdamW and the warmup-then-cosine schedule.
- `SFTTrainer` in [`alignment/trainers/sft.py`](../alignment/trainers/sft.py) fills in the SFT parts. `optional_settings` reads and validates the three optional keys. The constructor loads the pre-trained model, prints the `[model]` line, sets `max_len` to `min(max_len, context_length)` and calls `_load_examples`, which reads and encodes both slices and prints the `[data]` line. `evaluate` computes the token-weighted eval loss and `generation_metrics` the exact match and token F1. `train_step` is one forward pass under `runtime.autocast()`, `sft_loss`, backward, gradient clipping, an optimizer step and a scheduler step. `after_training` saves the checkpoint.

[`alignment/cli.py`](../alignment/cli.py) defines every flag of scripts 04 to 08 once: `--config`, `--model_config`, `--device`, `--max_steps`, `--limit` and each stage's paths (`--init`, `--out`, `--train_file`, `--valid_file` for SFT). `--limit N` caps both the training and the held-out slice at N records; `--max_steps N` stops after N steps. `load_stage` reads the stage config and its `"precision"` key; the SFT presets use `"autocast"` (float32 weights, bf16 autocast on a GPU), and `"bf16_master"` from [Chapter 4](04-pre-training.md) works here too.

[`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) loads and saves models. `load_pretrained` reads the bare state dict that pre-training saved together with the model config. `save_lm` writes the SFT checkpoint as a dictionary, `{"model": state_dict, "model_config": {...}}` plus the eval history, so later stages rebuild the right shape without being told the config. It writes through `atomic_torch_save` in [`core/io.py`](../core/io.py), which saves to a temporary file and renames it, so a crash never leaves a half-written checkpoint.

The tests pin this behaviour down. [`tests/test_alignment_data.py`](../tests/test_alignment_data.py) covers parsing with the summary after the story, the fixed prompt order, the response ending in exactly one 50256, `-100` on prompt and padding, dropping over-long examples, and `sft_loss` counting only response tokens; [`tests/test_sft_curriculum_metrics.py`](../tests/test_sft_curriculum_metrics.py) covers the curriculum order, the normalisation, exact match, token F1 and the trainer's new keys:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_alignment_data.py tests/test_sft_curriculum_metrics.py
```

```
......................                                                   [100%]
22 passed in 4.20s
```

## Run it

Every command runs from the repository root. Set the size preset and the device once; the rest of the chapter uses them:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

### Before you start

SFT starts from your Chapter 4 checkpoint, `runs/tutorial/$SIZE/pretrain/best_model_params.pt`. If you skipped Chapter 4 or deleted its outputs, this recreates them with the same command Chapter 4 runs (it skips the stage when the file exists):

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto pretrain --device "$DEVICE"
```

### Step 1: fine-tune your model

This is the chain's SFT step, the same command `tutorial/code/rebuild.py` runs (`--device "$DEVICE"` is added; with `auto` it changes nothing):

```bash
.venv/bin/python 04_sft.py --config config/sizes/$SIZE/sft_config.json --model_config config/sizes/$SIZE/model_config.json \
    --init runs/tutorial/$SIZE/pretrain/best_model_params.pt --out runs/tutorial/$SIZE/sft/sft_model.pt --device "$DEVICE"
```

Here is the output of the small preset's run on an Apple M4 Max GPU, from the chain run that produced `runs/tutorial/small/` (`tutorial/code/rebuild.py --size small`; progress lines trimmed):

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[model] 30.3M parameters from runs/tutorial/small/pretrain/best_model_params.pt
[data] train 18508 examples (1492 longer than 384 tokens dropped), eval 490 (10 dropped)
step 0: eval loss 2.9437 (pre-trained model, before SFT)
[logger] W&B not configured; logging to runs/tutorial/small/sft/sft_log.jsonl
step 1/1156 | loss 2.6845 | lr 1.04e-04 | grad_norm 1.19 | 8,229 tokens/s
step 10/1156 | loss 2.7455 | lr 1.40e-04 | grad_norm 0.82 | 16,958 tokens/s
...
step 250: eval loss 2.6612 (perplexity 14.31)
step 500: eval loss 2.6202 (perplexity 13.74)
step 750: eval loss 2.5860 (perplexity 13.28)
step 1000: eval loss 2.5625 (perplexity 12.97)
...
step 1150/1156 | loss 2.3493 | lr 3.00e-05 | grad_norm 0.81 | 13,857 tokens/s
step 1156: eval loss 2.5567 (perplexity 12.89)
[saved] runs/tutorial/small/sft/sft_model.pt (eval loss 2.5567, was 2.9437 before SFT)
```

It took 325 s. What each line tells you:

- `[runtime]`: the Apple GPU was picked automatically, with bf16 autocast over float32 weights.
- `[data]`: 18,508 of the first 20,000 train records fit in 384 tokens, so one epoch at batch 16 is 18,508 // 16 = 1,156 steps. The data loading is deterministic, so this line is the same on every machine.
- `step 0`: the pre-trained model's loss on the held-out stories given the prompt: 2.94, already far below the 10.8 (ln 50,257) of a model that guesses uniformly, because the model already writes TinyStories. That is your baseline.
- The `lr` column is the learning rate after the scheduler's step. It rises during the 50 warmup steps from 1e-4 to the peak 3e-4, and decays to `min_lr` 3e-5 by the last step.
- `tokens/s` counts real tokens (prompt and response, not padding) per second since the start, and `grad_norm` is the gradient norm before clipping; values above 1.0 get scaled down.
- The eval loss falls from 2.94 to 2.56 (perplexity 19.0 to 12.9), most of it in the first 250 steps: the model learns to use the prompt quickly, then refines. It never rises, so the learning rate is not too high for one epoch.

With `SIZE=tiny` on a CPU, the same command took 40 s to 2 minutes here (depending on what else was running) and moved the eval loss from 8.3144 to 7.5338 over 79 steps; a 2-layer, 64-wide model learns the format only a little.

The checkpoint records its own shape and history. [`inspect_checkpoint.py`](code/sft/inspect_checkpoint.py) reads it and rebuilds the model with `load_lm` from the file alone:

```bash
.venv/bin/python tutorial/code/sft/inspect_checkpoint.py --size "$SIZE"
```

```
['eval_history', 'eval_loss', 'eval_loss_before', 'model', 'model_config', 'steps']
{'n_layers': 6, 'emb_dim': 256, 'context_length': 1024, 'dtype': 'float32'}
2.943675721860623 [{'step': 250, 'eval_loss': 2.6612131187298433}, {'step': 500, 'eval_loss': 2.620208986077772}, {'step': 750, 'eval_loss': 2.585996242012623}, {'step': 1000, 'eval_loss': 2.5624985535565354}, {'step': 1156, 'eval_loss': 2.5567487873049664}] 1156
Gemma3Model 30260736
```

The `dtype` is recorded as float32, the precision the weights were trained in.

### Step 2: give it an instruction

`sample.py` from [Chapter 5](05-generation.md) wraps `--instruction` (a one-sentence summary), `--words` and `--features` in the same template the SFT data uses. First your SFT model (small preset, real output):

```bash
.venv/bin/python sample.py --checkpoint runs/tutorial/$SIZE/sft/sft_model.pt \
    --instruction "A dog finds a red ball in the park and shares it with a cat." --words "dog, ball, share" \
    --num_samples 2 --device "$DEVICE"
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[checkpoint] runs/tutorial/small/sft/sft_model.pt: language-model checkpoint (04 / 06 / 07), 30,260,736 parameters
--- sample 1/2 (180 tokens, ended with <|endoftext|>) ---
Write a story.
Words: dog, ball, share
Summary: A dog finds a red ball in the park and shares it with a cat.
Story: Once upon a time, there was a dog named Max. Max loved to play outside in the park. One day he found a ball in the park. He wanted to play with it, so he sat on the grass and picked it up.
Max was very happy to see the ball at home. The ball was very happy and could not see it. Max looked at the ball and felt happy. He wanted to play with the ball all day long.
...
Max took the ball back to his ball. He felt very sad and cried a lot. Now his ball was not real, but Tim was happy. The end.
--- sample 2/2 (200 tokens, stopped at --max_new_tokens) ---
Write a story.
Words: dog, ball, share
Summary: A dog finds a red ball in the park and shares it with a cat.
Story: Once upon a time, there was a big ball. The ball liked to play outside. One day, the dog saw a big ball. The ball was not in the grass. It was a red ball.
...
```

Then the same prompt to the pre-trained model you started from:

```bash
.venv/bin/python sample.py --checkpoint runs/tutorial/$SIZE/pretrain/best_model_params.pt \
    --model_config config/sizes/$SIZE/model_config.json \
    --instruction "A dog finds a red ball in the park and shares it with a cat." --words "dog, ball, share" \
    --num_samples 1 --max_new_tokens 120 --device "$DEVICE"
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
[checkpoint] runs/tutorial/small/pretrain/best_model_params.pt: pre-trained weights (02), 30,260,736 parameters
--- sample 1/1 (120 tokens, stopped at --max_new_tokens) ---
Write a story.
Words: dog, ball, share
Summary: A dog finds a red ball in the park and shares it with a cat.
Story: "Wow, that tree is so yummy and furry, you can have a special friend. Maybe someone left it in the tree."

The cat thought about it and said: "Okay, I want it to be a special kind of fun. I can have some fun or food, but you have to be careful when you're safe."
...
```

The base model writes TinyStories-style text that ignores the prompt. The SFT model starts a story about a dog and a ball in the park, uses two of the three required words, and the first sample ends with end-of-text and "The end." It is still a 30M-parameter model trained for 5 minutes: the plot wanders and the cat never shows up. Sampling uses `--seed` (default 2024), so the same command on the same device gives the same text; another device can give a different one.

### Step 3: measure prompt following

[`generation_scores.py`](code/sft/generation_scores.py) makes the measurement that `eval_generate_n` adds to training, for any checkpoints side by side: greedy generations for the first 16 held-out prompts, scored against the gold stories with exact match and token F1:

```bash
.venv/bin/python tutorial/code/sft/generation_scores.py --size "$SIZE" --device "$DEVICE"
```

```
[runtime] device=mps dtype=bfloat16 (weights float32)
runs/tutorial/small/pretrain/best_model_params.pt: exact match 0.000 | token F1 0.141 (16 greedy generations)
runs/tutorial/small/sft/sft_model.pt: exact match 0.000 | token F1 0.282 (16 greedy generations)

held-out example 0, gold: Ben and Mia were eager to ride the subway with their mom. They had never been on a subway before. They wanted to see the big trains and the tunnels and the peop ...
runs/tutorial/small/pretrain/best_model_params.pt: "I'm sorry, Mia, I'm sorry. I was wrong. I didn't mean to hurt you. I'm sorry, I was wrong. I was wrong. I didn't mean to hurt you. I'm sorry, I was wrong. I wa ...
runs/tutorial/small/sft/sft_model.pt: Ben and Mia are friends. They like to play in the park. They have a big, a big truck. They have a big truck. They have a big truck. "Let's go to the truck!" Ben ...
```

SFT doubled token F1, from 0.141 to 0.282: the SFT model starts with the prompt's characters ("Ben and Mia") where the base model picked up one name and looped. Exact match is 0 for both, as expected for whole stories. Greedy decoding also shows a weakness that sampling hides: the SFT model repeats itself ("They have a big truck." three times). Repetition comes back as a reward-hacking risk in [Chapter 9](09-reward-model.md).

## Experiments

### 1. A length curriculum, measured

Run SFT twice on the same 2,000 training records, once in shuffled order and once shortest first, with exact match and token F1 on 16 held-out generations. [`variant_config.py`](code/sft/variant_config.py) writes a copy of the preset's SFT config with some values changed into `runs/tutorial/$SIZE/sft_variants/<name>/`, with the log in the same folder, so the chain's own files are never touched:

```bash
.venv/bin/python tutorial/code/sft/variant_config.py --size "$SIZE" --stage sft --name shuffled --set eval_generate_n=16
.venv/bin/python tutorial/code/sft/variant_config.py --size "$SIZE" --stage sft --name length \
    --set curriculum=length --set eval_generate_n=16
```

```
[variant] wrote runs/tutorial/small/sft_variants/shuffled/sft_config.json with {"eval_generate_n": 16}; log in runs/tutorial/small/sft_variants/shuffled
[variant] wrote runs/tutorial/small/sft_variants/length/sft_config.json with {"curriculum": "length", "eval_generate_n": 16}; log in runs/tutorial/small/sft_variants/length
```

Then train each from your pre-trained model, with `--limit 2000` (for the tiny preset that is its whole slice):

```bash
for NAME in shuffled length; do
  .venv/bin/python 04_sft.py --config runs/tutorial/$SIZE/sft_variants/$NAME/sft_config.json \
      --model_config config/sizes/$SIZE/model_config.json --init runs/tutorial/$SIZE/pretrain/best_model_params.pt \
      --out runs/tutorial/$SIZE/sft_variants/$NAME/sft_model.pt --limit 2000 --device "$DEVICE"
done
```

The small preset's output on the Apple GPU (progress lines trimmed), shuffled first:

```
...
[data] train 1828 examples (172 longer than 384 tokens dropped), eval 490 (10 dropped)
step 0: eval loss 2.9437 (pre-trained model, before SFT)
...
step 1/114 | loss 2.6660 | lr 1.18e-04 | grad_norm 1.24 | 8,144 tokens/s
step 110/114 | loss 2.3191 | lr 3.10e-05 | grad_norm 0.74 | 9,912 tokens/s
step 114: eval loss 2.6708 (perplexity 14.45)
step 114: exact match 0.000 | token F1 0.255 (16 greedy generations)
[saved] runs/tutorial/small/sft_variants/shuffled/sft_model.pt (eval loss 2.6708, was 2.9437 before SFT)
...
step 1/114 | loss 2.6362 | lr 1.18e-04 | grad_norm 2.16 | 3,733 tokens/s
step 110/114 | loss 2.8537 | lr 3.10e-05 | grad_norm 0.69 | 9,838 tokens/s
step 114: eval loss 2.7054 (perplexity 14.96)
step 114: exact match 0.000 | token F1 0.259 (16 greedy generations)
[saved] runs/tutorial/small/sft_variants/length/sft_model.pt (eval loss 2.7054, was 2.9437 before SFT)
```

**Table:** Shuffled order against the length curriculum, same 1,828 examples and 114 steps (small preset, Apple GPU)

| Order | Eval loss (before → after) | Exact match | Token F1 | Train loss at step 110 |
|---|---|---|---|---|
| shuffled (default) | 2.9437 → 2.6708 | 0.000 | 0.255 | 2.3191 |
| length (shortest first) | 2.9437 → 2.7054 | 0.000 | 0.259 | 2.8537 |

The curriculum did not help here. Its eval loss is 0.035 worse, and the token F1 difference (0.004 on 16 generations) is noise. One reason is visible in the schedule: the curriculum serves the longest stories last, while the learning rate is already decaying to its minimum, so the stories that most need updates get the smallest ones, and the model's final updates all come from one end of the length range. The training loss at step 110 is not comparable between the two runs, because it is measured on different batches (the longest stories against a random mix). Curricula tend to matter more when a model starts from scratch or the hard examples are rare; this model already writes stories. Try `--set epochs=2` with the length curriculum and see whether a second pass closes the gap.

You can score both variants against your chain model with the script from Step 3: `--checkpoints sft runs/tutorial/$SIZE/sft_variants/length/sft_model.pt`.

### 2. How many examples each max_len keeps

This needs no model and runs in a few seconds:

```bash
.venv/bin/python tutorial/code/sft/max_len_fit.py
```

```
train first 20,000: max_len 256: kept 13,472, dropped 6,528 -> 842 steps at batch 16
train first 20,000: max_len 384: kept 18,508, dropped 1,492 -> 1,156 steps at batch 16
train first 20,000: max_len 512: kept 19,357, dropped 643 -> 1,209 steps at batch 16
valid first 500: max_len 256: kept 336, dropped 164 -> 21 steps at batch 16
valid first 500: max_len 384: kept 490, dropped 10 -> 30 steps at batch 16
valid first 500: max_len 512: kept 495, dropped 5 -> 30 steps at batch 16
```

256 would throw away a third of the data, and the dropped ones are the longest stories, so the model would learn that stories are short. 512 keeps almost everything for 5% more steps, but RLHF later generates up to 256 new tokens after the prompt, and pre-training used 512-token blocks, so 384 leaves room.

### 3. More to try

- Change the learning rate: `variant_config.py --stage sft --name lr_low --set learning_rate=3e-5 --set min_lr=3e-6` (the full preset's rate), train as in Experiment 1, and compare eval loss and samples.
- Train on the prompt too. In a copy of `alignment/data/sft.py` on your own branch, make `build_sft_example` return `labels = input_ids`, retrain, and sample. The model now also learns to write prompts, so it may start writing `Words:` lines inside its stories.

## Exercises

1. In the collated batch of "Label masking", row 1 has 55 labelled positions. How many terms does `sft_loss` average over for that row, and which positions make the predictions?

<details><summary>Answer</summary>

55. The labels at positions 34 to 88 (`" Once"` through the real end-of-text) are not `-100`. After the shift, the logits at positions 33 to 87 predict them, starting with the prediction made at `:`. Position 0's label is never used, and padding positions 89 to 94 carry `-100`.

</details>

2. Why does `encode_response` append 50256 instead of encoding the string `"<|endoftext|>"`?

<details><summary>Answer</summary>

`encode_ordinary` treats the string as plain characters and splits it into 7 tokens, `[27, 91, 437, 1659, 5239, 91, 29]`. The model would learn to type those characters, not to emit the single end-of-text token that pre-training used and that generation stops on.

</details>

3. Suppose you built the labels by masking every token whose id is 50256. What changes in the batch above?

<details><summary>Answer</summary>

Every real end-of-text label disappears, so the model is never trained to stop. [`mask_by_id.py`](code/sft/mask_by_id.py) applies both rules to the same two records:

```bash
.venv/bin/python tutorial/code/sft/mask_by_id.py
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

6. A model writes the gold story word for word but leaves out every comma and full stop and writes "The" as "the". What are its exact match and token F1, and why?

<details><summary>Answer</summary>

Both are 1.0. Normalisation lowercases, deletes punctuation and the articles, and collapses whitespace before comparing, so the two texts become identical. That is the point of the normalisation, and also why neither score can tell you anything about punctuation or style.

</details>

## Troubleshooting

- `[tutorial] runs/tutorial/<size>/pretrain/best_model_params.pt does not exist yet`: run the "Before you start" block. `rebuild.py` prints each command before it runs it.
- A long pause with `[data] downloading TinyStories-Instruct-train.txt` on the first run: the Instruct files are being downloaded from Hugging Face (2.7 GB). Run `tutorial/code/sft/get_instruct_data.py` once and let it finish; if it is interrupted, run it again.
- `SystemExit` saying there is not even one full batch: `--limit` is too small for the batch size after over-long examples are dropped. The first records of the train file are unusually long; raise `--limit` to a few hundred.
- Your log from an earlier run is gone: `RunLogger` opens the config's `log_path` fresh at the start of every run. The chain's log lives in `runs/tutorial/$SIZE/sft/`; run experiments with `variant_config.py`, whose copies log to their own folder.
- Different numbers from the ones above: on a CPU a rerun reproduces every number exactly (same versions, fixed seeds). On an Apple or NVIDIA GPU the bf16 sums run in a different order from run to run, so the losses agree to two or three decimals, and greedy generations can differ after a few dozen tokens.
- `[runtime]` says `cpu` on a machine with a GPU: set `DEVICE=mps` (Mac) or `DEVICE=cuda` (Linux). If PyTorch cannot use the GPU, the script stops with a message such as `--device cuda requested but torch.cuda.is_available() is False`, which points at the PyTorch install rather than the tutorial.

## On your hardware

**Mac (Apple GPU).** Measured on an Apple M4 Max: the small preset's SFT step took 325 s at about 13,900 tokens/s, and the two 114-step runs of Experiment 1 took about 1 and 2.5 minutes while other jobs shared the GPU. At the full preset's size (164.7M parameters with the GPT-2 vocabulary), an earlier measurement of 20 SFT steps on random weights ran at 1,700 to 2,300 tokens/s; the full SFT slice holds 4,326,872 tokens, so a full run is about 30 to 45 minutes of training steps here plus five evaluations.

**Linux, NVIDIA DGX GB10.** The code takes the CUDA path with the same precision policy: float32 weights and bf16 autocast. For the full preset, weights, gradients and the two AdamW moments cost 4 + 4 + 4 + 4 = 16 bytes per parameter, 164.7M x 16 = 2.6 GB, before activations; a batch of 16 sequences of at most 384 tokens adds activations on top. The GB10's 128 GB of unified memory holds this many times over. Run the full chain step with `SIZE=full DEVICE=cuda` and watch `nvidia-smi` for memory use and GPU utilisation; your own run gives the speed.

**Linux, NVIDIA RTX 4090.** The same 2.6 GB of training state fits easily in 24 GB. If you raise `batch_size` or `max_len` in your own preset and run out of memory, the error appears at the first `train_step`; `nvidia-smi` during a run shows how close you are.

## Recap

- A base model continues text; SFT trains it on prompt and response pairs so that following the prompt becomes the likely continuation.
- TinyStoriesInstruct records have fields in 65 different orders; `parse_record` treats every header as a field boundary, keeps paragraph breaks and drops `Random sentence:`. The prompt is a fixed template (`Write a story.`, Words, Features, Summary, `Story:`); the response is a space, the story and the single token 50256.
- Labels are `-100` on the prompt and the padding, so the loss covers the story and its end-of-text only. Padding uses the same id 50256, so masks go by position, never by id; over-long examples are dropped, not cut.
- Your small model's eval loss fell from 2.94 to 2.56 in 325 s, and token F1 against the gold stories doubled from 0.141 to 0.282.
- `"curriculum": "length"` serves the shortest stories first; on the small preset it did slightly worse than shuffling. `"eval_generate_n"` adds exact match and token F1 of greedy generations to every evaluation; for whole stories exact match is always 0, and token F1 measures word overlap, not quality.
- The SFT checkpoint is `{"model": state_dict, "model_config": {...}}` plus its eval history, so later stages rebuild the model from the file alone.

Next: [Chapter 9 — The reward model](09-reward-model.md).
