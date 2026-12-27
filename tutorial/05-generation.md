# Chapter 5 — Generating stories

> You will turn the checkpoint you pre-trained in Chapter 4 into stories, and understand every knob that decides which word comes next: greedy decoding, temperature, top-k and top-p.

**Time:** ~40 min reading, ~5 min running (tiny) or ~10 min (small).  **Needs:** Chapter 4 outputs (`runs/tutorial/$SIZE/pretrain/best_model_params.pt`).

## Why this matters

A validation loss of 2.51 tells you the model predicts the next token well on average; it does not tell you whether its stories make sense. Generating text is how you see what it learned. Generation is also the inner loop of everything after this chapter: supervised fine-tuning reports exact-match scores on generated stories, the reward model is probed with generated text, and every PPO and GRPO step samples a batch of responses before it learns anything. The sampling code you meet here is the same code those stages call, so understanding it now makes the alignment chapters much easier to read.

## The idea

The model never writes a story directly. Given a sequence of tokens it outputs one score per vocabulary token for the next position; these scores are called **logits**. **Generation** is a loop:

1. Run the model on the tokens so far and keep the logits of the last position.
2. Turn the logits into probabilities with the softmax function.
3. Pick one token from those probabilities.
4. Append it and repeat, until you have enough tokens or the model emits the end-of-text token.

This is **autoregressive** generation: each new token depends on every token before it, including the ones the model just wrote. Step 3 is where all the choices are:

- **Greedy decoding** always picks the most likely token. It is repeatable, but text tends to loop.
- **Sampling** draws a token at random in proportion to its probability, so each run gives a different story.
- **Temperature** divides the logits before the softmax. Below 1 it sharpens the distribution towards the top choices; above 1 it flattens it towards randomness. Temperature 0 is the limit of sharpening, and the code treats it as greedy decoding.
- **Top-k** keeps only the k highest-scoring tokens and sets the others to minus infinity, so a rare, odd token can never be drawn.
- **Top-p**, also called **nucleus sampling** (Holtzman et al., 2019), sorts the tokens by probability and keeps the smallest set whose probabilities add up to at least p. Unlike top-k, the number of tokens it keeps adapts to the model's confidence: one token when the model is sure, hundreds when many continuations are plausible.

In this repository the three filters run in a fixed order: temperature, then top-k, then top-p, and finally the random draw. You can combine them, for example temperature 0.8 with top-k 50.

From Chapter 3 you know that every story in the training data ends with `<|endoftext|>` (id 50256). A trained model learns to emit it when a story is finished. Whether generation **stops** there is a choice the generator makes, not the model.

## Code tour

### The sampling step: `core/sampling.py`

Every generator in the repository ends each step with `sample_next` from [`core/sampling.py`](../core/sampling.py). (Code excerpts in this chapter leave out docstrings and type hints.)

```python
def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    if top_p is not None:
        _check_top_p(top_p)
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
```

Temperature 0 returns the `argmax` instead of dividing by zero, and `masked_fill` returns a new tensor rather than editing the logits in place. With `top_p=None`, the default, the code path is exactly the temperature and top-k sampler the project had before top-p existed, so every older run draws the same tokens. The nucleus filter itself sorts each row and drops a token once the probability mass ranked **above** it has already reached p:

```python
sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
sorted_probs = torch.softmax(sorted_logits, dim=-1)
mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
drop_sorted = mass_before >= top_p
drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
return logits.masked_fill(drop, float("-inf"))
```

Because the test is on the mass *before* a token, the token that pushes the running sum past p is kept, and the most likely token is always kept. `top_p` must be in (0, 1]; anything else raises a `ValueError`.

### The model's own generator: `Gemma3Model.generate`

[`architecture/gemma3.py`](../architecture/gemma3.py) has the generator the notebook uses. Its signature and loop, with the cache branch left out (Chapter 6 is about it):

```python
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None,
             use_cache=False, num_sink_tokens=0, top_p=None):
    ctx_len = self.cfg["context_length"]
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
        logits, _ = self(idx_cond)
        idx_next = sample_next(logits[:, -1, :], temperature, top_k, top_p=top_p).unsqueeze(1)
        idx = torch.cat((idx, idx_next), dim=1)
        if eos_id is not None:
            finished = finished | (idx_next.squeeze(1) == eos_id)
            if bool(finished.all()):
                break
    return idx
```

It is the four-step loop from above. Properties worth knowing:

- **It re-runs the whole sequence every step** (unless `use_cache=True`). The cost of each step grows with the length; Chapter 6 measures it and removes it.
- **End-of-text stops only if you ask.** With the default `eos_id=None` it always produces exactly `max_new_tokens` tokens: when the model emits `<|endoftext|>` it keeps going and starts a new story. With `eos_id=50256` it stops once **every** row has produced that token; in a batch, rows that finish first keep sampling until the last one is done.
- **Defaults: temperature 1.0, no top-k, no top-p.** That is pure sampling from the full 50,257-token distribution, exactly what the original notebook did.
- **`temperature=0` is greedy** through `sample_next`.
- **One prompt length per batch.** `idx` is a single tensor, so several prompts must have the same length.
- **Sampling happens in the logits' own dtype** (bf16 for a bf16 model), as in the original code.

### The batched sampler: `alignment/rl/sampling.py`

The alignment stages need batches of prompts with different lengths, and generations that stop at the end of **each** story. [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) provides both without changing the model. Its `generate(model, prompts, max_new_tokens, temperature, top_k, eos_id, ctx, use_cache, top_p)` takes a list of prompts (lists of token ids) and **right-pads** them into one tensor. Its docstring shows the layout:

```text
row 0: [p p p t t . . .]   <- reads logits at index 4, writes the new token at index 5
row 1: [p p p p p p t .]   <- reads logits at index 6, writes the new token at index 7
```

Each row reads the logits at its own last real token. Attention is causal (a position only looks left), so real tokens never see the padding to their right, and each row gets exactly the result it would get alone. A row that produces `eos_id` (default 50256) stops growing at once, and the loop ends when every row is done. It returns only the **new** tokens of each row, ending with `eos_id` if the row finished, and it samples in float32 (`logits.float()`) whatever the model's dtype. It refuses a prompt plus `max_new_tokens` longer than `context_length`.

### `sample.py`: stories from any checkpoint

[`sample.py`](../sample.py) is the command-line way to read a model. It detects the file format (`best_model_params.pt` from pre-training, `sft_model.pt`, `ppo_policy.pt`, `grpo_policy.pt`), loads it with the loaders in [`analysis/checkpoints.py`](../analysis/checkpoints.py), seeds every random generator (`--seed`, default 2024), and samples `--num_samples` continuations of one prompt in a single batch through the alignment sampler above, so every row stops at `<|endoftext|>`. Its defaults are `--temperature 0.8 --top_k 50 --max_new_tokens 200` and the prompt "Once upon a time". A pre-training checkpoint stores weights without their shape, so for it you also pass `--model_config`.

### The notebook: `03_inference.ipynb`

[`03_inference.ipynb`](../03_inference.ipynb) builds the model, loads the tokenizer and a checkpoint, then generates 200 tokens after five prompts with `model.generate(context, 200)`. Cell 2 sets `model_config["dtype"] = torch.bfloat16`, so the notebook keeps bf16 weights; cell 4 picks the device (CUDA, then the Apple GPU, then the CPU) and loads `data/models/best_model_params.pt`, the file the full pre-training run writes. Two of the fixes in [`FIXES.md`](../FIXES.md) live in cell 4: the original loaded a path the training script never writes, and never moved the model or the prompts to the GPU. The notebook reads `config/model_config.json` (the full 270M shape) through `from architecture import model_config`. To use it on your own chain's model, change those two paths in cells 0 and 4 to `config/sizes/$SIZE/model_config.json` and `runs/tutorial/$SIZE/pretrain/best_model_params.pt`; [`tutorial/code/generation/notebook_cells.py`](code/generation/notebook_cells.py) runs cells 0 and 2 to 5 unchanged with exactly those two paths swapped, which is what the next section does.

### Loading `best_model_params.pt`

`02_pre_training.py` saves a bare `state_dict`: a dictionary from parameter names to tensors, with no record of the config. To load it you must first build a model of the same shape, from the same model config. Two ways exist in this repository: the notebook's `Gemma3Model(model_config)` followed by `model.load_state_dict(torch.load(path))`, and `load_pretrained(path, model_config_path)` in [`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py), which builds the model in float32 and returns `(model, model_config)` on the CPU. If the shapes differ, `load_state_dict` refuses (see Troubleshooting). Settings that change no weight's shape, such as `context_length` or `sliding_window`, are **not** checked, so keep the config next to the checkpoint.

## Run it

Every command runs from the repository root. Set the size preset and the device once:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** This chapter reads Chapter 4's checkpoint. If you skipped Chapter 4 or deleted its output, this creates it (and reports a finished run instead of training again if it exists):

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --upto pretrain --device "$DEVICE"
```

The outputs below come from the small preset's chain (`tutorial/code/rebuild.py --size small`: 5,000 micro-batches, best validation loss 2.51) on an Apple M4 Max. They were produced with `DEVICE=cpu` unless a line says `[mps]`, so you can reproduce them exactly on a CPU. With `SIZE=tiny` the same commands run in seconds, but the tiny model's text is still gibberish: it trained for only 400 micro-batches.

### Temperature, top-k and top-p on toy logits

Five candidate words with fixed scores, filtered every way `sample_next` can filter them:

```bash
.venv/bin/python tutorial/code/generation/toy_logits.py
```

```text
temperature 0.5     dog=0.718  cat=0.264  ball=0.013  tree=0.005  moon=0.000
temperature 1.0     dog=0.543  cat=0.329  ball=0.073  tree=0.045  moon=0.010
temperature 2.0     dog=0.389  cat=0.303  ball=0.143  tree=0.112  moon=0.053
top-k 2, temp 1.0   dog=0.622  cat=0.378  ball=0.000  tree=0.000  moon=0.000
top-p 0.8, temp 1.0 dog=0.622  cat=0.378  ball=0.000  tree=0.000  moon=0.000
top-p 0.9, temp 1.0 dog=0.574  cat=0.348  ball=0.078  tree=0.000  moon=0.000
1000 draws at temp 1.0: {'dog': 531, 'cat': 325, 'ball': 73, 'tree': 63, 'moon': 8}
temperature 0 (greedy): dog
```

Read it row by row. At temperature 0.5, "dog" takes 72% and "moon" practically vanishes; at 2.0 even "moon" gets 5%. Top-k 2 removes everything but "dog" and "cat" and shares the probability between them in the same ratio as before. Top-p 0.8 happens to keep the same two words: "dog" and "cat" hold 0.872, so once "cat" is in, the mass before "ball" is already past 0.8. Top-p 0.9 keeps "ball" too, because the mass before it (0.872) is still below 0.9. The 1,000 random draws land close to the temperature-1.0 probabilities, and temperature 0 returns the best word.

### Greedy decoding through both generators

[`greedy_demo.py`](code/generation/greedy_demo.py) loads your checkpoint with `load_pretrained` and decodes 12 tokens greedily three times per device: twice with `model.generate(..., temperature=0)`, once with the alignment sampler.

```bash
.venv/bin/python tutorial/code/generation/greedy_demo.py --size "$SIZE" --devices cpu "$DEVICE"
```

```text
[cpu] model.generate twice identical: True; same as alignment greedy: True
[cpu] 'Once upon a time, there was a little girl named Lily. She loved to'
[mps] model.generate twice identical: True; same as alignment greedy: True
[mps] 'Once upon a time, there was a little girl named Lily. She loved to'
```

Greedy decoding is repeatable and gives the same tokens through both generators and on both devices. It also shows what the model finds most likely: the most common opening in TinyStories.

### Stories from your model with `sample.py`

Three samples at the defaults (temperature 0.8, top-k 50, seed 2024), stopping at `<|endoftext|>`:

```bash
.venv/bin/python sample.py --checkpoint "runs/tutorial/$SIZE/pretrain/best_model_params.pt" \
    --model_config "config/sizes/$SIZE/model_config.json" --num_samples 3 --device "$DEVICE"
```

```text
[runtime] device=cpu dtype=float32 (weights float32)
[checkpoint] runs/tutorial/small/pretrain/best_model_params.pt: pre-trained weights (02), 30,260,736 parameters
--- sample 1/3 (95 tokens, ended with <|endoftext|>) ---
Once upon a time, there was a little girl named Lily. She loved to hug her mom and dad. One day, Lily's mommy put away her in the bathtub. Lily was so happy and ate the cookies.

From that day on, Lily and her family went to the beach. Everyone in the family was so happy they could go on a new way to watch. Lily was happy that she could play it with her friends and they would play together in the forest.
--- sample 2/3 (121 tokens, ended with <|endoftext|>) ---
Once upon a time, there was a boy named Timmy. Timmy loved to play outside in the park. One day, he found a pretty dress that he wanted to play with. Timmy thought about it and decided to play a game where he wanted to make it for himself.
...
--- sample 3/3 (82 tokens, ended with <|endoftext|>) ---
Once upon a time, there was a little girl called Sue. She was very sad because she loved to help her friends. All her friends were different than any of her friends. Together, they saw a bird and wanted to play with a lot of friends. They played games with the bird for a little while, and soon the bird saw her friends. They all played together every day, and the bird had a fun day.
```

(This run used `--device cpu`; on the Apple GPU the stories differ, because the random draws and the bf16 autocast rounding differ.) After 20.5 million tokens of training, the 30M-parameter model writes grammatical sentences with named characters, dialogue-free plots and a typical TinyStories ending, and every story ends with `<|endoftext|>` on its own. The plots do not hold together yet ("put away her in the bathtub ... and ate the cookies"); that is what more training, and later fine-tuning, improve.

### How many tokens top-p keeps

Top-k always keeps 50 tokens. [`nucleus_demo.py`](code/generation/nucleus_demo.py) counts how many tokens top-p keeps at each of 64 positions of a validation story, then samples a story with `model.generate(..., top_p=0.9, eos_id=50256)`:

```bash
.venv/bin/python tutorial/code/generation/nucleus_demo.py --size "$SIZE" --device "$DEVICE"
```

```text
tokens kept over 64 positions of a validation story (vocabulary 50,257):
  top-k 50      : always 50
  top-p 0.5     : median      2, min     1, max     85
  top-p 0.9     : median     24, min     1, max    802
  top-p 0.95    : median     65, min     1, max   1636
top-p 0.9 sample (107 new tokens, ended with <|endoftext|>: True):
Once upon a time, there was a little girl named Lily. She loved to play with her toys and her pictures. One day, her friend named Timmy, wanted to play with his new cars that could trust him and play with his friend. They had a long, silly puppy and Timmy wanted to play with it all day.
...
```

With top-p 0.9 the nucleus is a single token at some positions (the model is sure, for example after "Once upon a") and 802 tokens at others (the start of a new sentence, where many words are plausible). That adaptivity is why top-p is popular. The same command on the tiny model keeps a median of 37,339 tokens at p = 0.9: a barely trained model spreads its probability over most of the vocabulary, and its sample is random words.

`sample.py` takes the same filter with `--top_p`. Pass `--top_k 0` as well, so the default top-k of 50 does not cut the nucleus first:

```bash
.venv/bin/python sample.py --checkpoint "runs/tutorial/$SIZE/pretrain/best_model_params.pt" \
    --model_config "config/sizes/$SIZE/model_config.json" --top_k 0 --top_p 0.9 --max_new_tokens 80 --device "$DEVICE"
```

```text
[runtime] device=cpu dtype=float32 (weights float32)
[checkpoint] runs/tutorial/small/pretrain/best_model_params.pt: pre-trained weights (02), 30,260,736 parameters
--- sample 1/1 (80 tokens, stopped at --max_new_tokens) ---
Once upon a time, there was a little girl named Lily. Lily loved to eat cookies and eat lots of cookies. One day, Lily's mommy took her to a restaurant and put it in the pot. 

Lily's mommy told her that it's important to listen to a party with a hug and a treat them to eat. Lily's mommy and daddy gave her a big hug.
```

A value outside (0, 1] stops with `--top_p must be in (0, 1], got ...`.

### The two generators side by side, and the end of a story

[`generate_demo.py`](code/generation/generate_demo.py) samples with temperature 1.0 and top-k 50 three ways (seed 42): `model.generate` on one prompt, the alignment sampler on a batch of two prompts of different lengths, and `model.generate` again with `eos_id`. Each makes at most 25 new tokens.

```bash
.venv/bin/python tutorial/code/generation/generate_demo.py --size "$SIZE" --device "$DEVICE"
```

```text
model.generate -> 25 new tokens:
'Once upon a time there was a pumpkin. The fairy was a little girl in the garden. Every day the little girl would visit the zoo and learn new things.\n'
sampling.generate (eos_id=50256) took 3.08 s
  prompt 4 tokens -> 25 new, ends with eos: False
   'Once upon a time, there was an ancient tree with a happy puppy running towards his body and making a lot of noise. \n\nThe'
  prompt 7 tokens -> 25 new, ends with eos: False
   "A little girl went to the woods with her neighbor's friends. She asked her to take his surprise, Sue. \n\nThe three years old was filled"
model.generate(eos_id=50256) -> 25 new tokens, ends with eos: False
'Once upon a time there was a pumpkin. He was very special because he had been brave. But it was too expensive. \n \nBut after a while,'
```

25 tokens are too few to finish a story, so nobody stopped. The notebook's call shows what happens when a story does finish and no stop is requested. [`notebook_cells.py`](code/generation/notebook_cells.py) runs the notebook's cells 0 and 2 to 5 (bf16 weights, `model.generate(context, 200)`, no top-k, no stop) on your checkpoint:

```bash
.venv/bin/python tutorial/code/generation/notebook_cells.py --size "$SIZE"
```

```text
<All keys matched successfully>
Once upon a time there was a pumpkin. The missile was very little. Everyone in the garden was happy. Every day the ant loved the piano: the whale was always happy and the people on everyone. ... And then he realized that keeping it better to be safe and your day having a lot of fun.<|endoftext|>Once upon a time there was a little girl named Lucy. She loved to go outside with her mommy and daddy. ...
```

The load worked (every key matched). The model ended its story with `<|endoftext|>`, and because the notebook passes no `eos_id`, `model.generate` printed the marker as text and began a new story. The odd words ("missile", "crit Fred") come from sampling the full vocabulary at temperature 1.0 with no top-k: the long tail of unlikely tokens gets drawn now and then. The notebook picks the Apple GPU here, so this text is not repeatable across machines.

### bf16 or fp32 weights for inference?

The notebook keeps bf16 weights. Chapter 4's float32 rule is about **training**, where tiny updates must not round away; at inference nothing is updated, and `load_state_dict` simply converts the fp32 checkpoint to bf16 as it copies. [`bf16_vs_fp32.py`](code/generation/bf16_vs_fp32.py) loads the same weights both ways and compares the next-token distributions after "Once upon a time there was a pumpkin. It was":

```bash
.venv/bin/python tutorial/code/generation/bf16_vs_fp32.py --size "$SIZE" --device "$DEVICE"
```

```text
fp32 weights: top-5 ' very' 0.338, ' a' 0.180, ' so' 0.170, ' big' 0.027, ' the' 0.019
   probability mass outside the top 50 tokens: 0.10
bf16 weights: top-5 ' very' 0.345, ' so' 0.174, ' a' 0.174, ' big' 0.026, ' the' 0.019
   probability mass outside the top 50 tokens: 0.10
KL(fp32 || bf16) = 0.0003 nats
```

The KL divergence (Kullback-Leibler; it measures how different two distributions are, 0 means identical) is 0.0003 nats: bf16 shifts a probability by about 0.01 at most and can swap two near-tied tokens (" a" and " so" here), which changes individual samples but not the quality of the text. bf16 halves the memory of the weights. With `--device mps` the numbers agree with these to within 0.001. Note the last line of the fp32 block: 10% of the probability lies outside the top 50 tokens, which is the long tail top-k 50 cuts off.

## Experiments

**Watch the stop rules work.** Pretend the full stop is the end token: GPT-2 encodes "." as id 13.

```bash
.venv/bin/python tutorial/code/generation/generate_demo.py --size "$SIZE" --device "$DEVICE" --eos_id 13
```

```text
model.generate -> 25 new tokens:
'Once upon a time there was a pumpkin. The fairy was a little girl in the garden. Every day the little girl would visit the zoo and learn new things.\n'
sampling.generate (eos_id=13) took 1.80 s
  prompt 4 tokens -> 21 new, ends with eos: True
   'Once upon a time, there was an ancient tree with a happy puppy running towards his body and making a lot of noise.'
  prompt 7 tokens -> 6 new, ends with eos: True
   "A little girl went to the woods with her neighbor's friends."
model.generate(eos_id=13) -> 5 new tokens, ends with eos: True
'Once upon a time there was a pumpkin. It was so happy.'
```

Same seed, so the first sample and the batch match the previous run up to their first full stop. In the batch, each row stopped at its own first "." (after 21 and 6 new tokens) while the other kept going, and the batch ended once both were done.

**Temperature on the real model.** Run `sample.py` at a low and a high temperature (one sample each, 80 tokens):

```bash
for t in 0.3 1.5; do
  .venv/bin/python sample.py --checkpoint "runs/tutorial/$SIZE/pretrain/best_model_params.pt" \
      --model_config "config/sizes/$SIZE/model_config.json" --temperature "$t" --max_new_tokens 80 --device "$DEVICE"
done
```

```text
--- sample 1/1 (80 tokens, stopped at --max_new_tokens) ---
Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. One day, she found a big, red apple on the ground. She was so happy and started to play with it.

Lily's mommy was very happy. She said, "Lily, you need to be careful with the apple. You can have some fun and eat your lunch."
--- sample 1/1 (46 tokens, ended with <|endoftext|>) ---
Once upon a time of food."

From that day while Mommy were walking around the ocean, it hopped from her chair. They had built an important plan to open space whenever a magical sight of any friends looked and laughed in the air!
```

At 0.3 the story is the safest and most coherent one in this chapter, and also the most predictable. At 1.5 the model leaves the rails in the second token ("Once upon a time of food.") and never recovers. Most story generation uses 0.7 to 1.0 with top-k or top-p.

## Exercises

1. You want the same story every time you run a prompt. Which arguments do you use, and which generators support them?
2. With the toy logits, what would top-k 1 give, and how does it compare with temperature 0? What does top-p give for a very small p such as 0.1?
3. Why can `alignment/rl/sampling.py` batch prompts of different lengths with right-padding and no attention mask, and still give each row the same result as running it alone?
4. The notebook prints "...and they all lived happily.<|endoftext|>Once upon a time, there was..." for your model. Is the model broken? How do you make it stop at the end of the story?
5. Top-p 0.9 kept a single token at some positions and 802 at others. Give one reason to prefer top-p over top-k 50, and one situation where top-k 50 is the safer choice.

<details><summary>Answer</summary>

1. `temperature=0` (greedy decoding). Both generators support it, because both end in `sample_next`, which returns the `argmax` for temperature 0: `model.generate(context, n, temperature=0)` or `generate(model, [prompt_ids], n, temperature=0)` from `alignment/rl/sampling.py`, and `sample.py --temperature 0`. Expect repetition from greedy text. A fixed seed (`sample.py --seed`, `torch.manual_seed`) also makes a sampled story repeatable, but only on the same machine, device and settings.
2. Top-k 1 keeps only "dog", so the softmax gives it probability 1.0 and every draw is "dog": the same choice as greedy decoding, reached by masking instead of `argmax`. Top-p 0.1 also keeps only "dog": the mass before "dog" is 0, which is below 0.1, and the mass before "cat" is 0.543, which is not. The most likely token is always kept, so top-p never empties a row.
3. Attention is causal: position i only looks at positions 0 to i. With right-padding all padding sits to the right of every real token, so no real token ever attends to it. Each row reads its logits at its own last real position and writes the new token right after it, so the padding never influences any row.
4. No, that is the expected behaviour: the model ended the story correctly with `<|endoftext|>`, and with the default `eos_id=None`, `model.generate` has no stop rule. Call `model.generate(context, 200, eos_id=50256)`, use `sample.py` or the alignment sampler (both stop at 50256), or cut the text at the first `<|endoftext|>`.
5. Top-p adapts: when the model is sure, it does not dilute the choice with 49 bad tokens, and when many words fit it allows more than 50 of them. Top-k 50 is safer when the distribution is very flat (an undertrained model, a high temperature): top-p 0.9 then keeps tens of thousands of tokens, as the tiny model showed, while top-k still caps the choice at 50.

</details>

## Troubleshooting

- **`size mismatch for tok_emb.weight: copying a param with shape torch.Size([50257, 64]) from checkpoint, the shape in current model is torch.Size([50257, 256])`.** The model was built from a different model config than the one used in training (here the tiny checkpoint with the small config). Pass the config of the same preset: `--model_config config/sizes/$SIZE/model_config.json`.
- **`prompt + max_new_tokens = 1104 exceeds context_length 1024; shorten the prompt or lower --max_new_tokens`.** `sample.py` and the alignment sampler refuse to run past the context (`model.generate` crops to the last `context_length` tokens instead). The tiny and small presets have a 1,024-token context.
- **`top_p must be in (0, 1], got ...`** (or `--top_p must be in (0, 1], got ...` from `sample.py`). Pass a value above 0 and at most 1; `top_p=1.0` keeps every token.
- **Gibberish made of rare words.** Either the checkpoint is barely trained (the tiny preset, or a run stopped early: check the validation loss in `runs/tutorial/$SIZE/pretrain/train_log.jsonl`), or you are sampling the full vocabulary at temperature 1.0 or above with no top-k or top-p.
- **A seeded story differs between the CPU and the GPU.** Expected: the random draws come from a different generator on each device, and bf16 autocast rounds differently. Greedy decoding usually agrees, as the greedy demo showed; near-ties can still flip.

## On your hardware

**Mac (Apple GPU).** Everything in this chapter runs on the CPU or `mps` in seconds for the tiny and small presets. The notebook and `sample.py` pick `mps` with `--device auto`. Generating 200 tokens with the full 270M configuration takes about 16 ms per token without a KV cache on an M4 Max (random bf16 weights, measured with `tutorial/code/generation/time_generate.py --size full`); Chapter 6 shows how much the cache saves.

**Linux, NVIDIA DGX GB10.** After the full pre-training run of Chapter 4 finishes, `data/models/best_model_params.pt` (or your `--out_dir`) is your model. Run `sample.py --checkpoint <that file> --model_config config/model_config.json`, or open `03_inference.ipynb`, which picks `cuda`. The 270M model in bf16 holds 164.7M parameters x 2 bytes = 329 MB of weights; generation needs little memory beyond that, so `nvidia-smi` will show the process far below the GPU's capacity.

**Linux, RTX 4090 (24 GB).** The same commands; the weights fit many times over. If you trained on the DGX, copy the checkpoint and its model config together.

What good output from the full model looks like: short sentences, a few named characters, plain vocabulary, mostly correct grammar, something that happens, and `<|endoftext|>` when the story ends. Some odd word choices and drifting plots are normal for a model this size.

## Recap

- Generation is a loop: run the model, take the last position's logits, turn them into probabilities, pick a token, append, repeat.
- Temperature reshapes the distribution (below 1 sharper, above 1 flatter); top-k keeps a fixed number of tokens; top-p keeps the smallest set reaching mass p, so its size adapts to the model's confidence; temperature 0 is greedy.
- Every generator ends in `sample_next` from `core/sampling.py`, filters in the order temperature, top-k, top-p.
- `Gemma3Model.generate` re-runs the sequence each step by default and stops early only with `eos_id` (once every row has produced it); the alignment sampler batches prompts of any length, samples in fp32 and stops each row at `<|endoftext|>`.
- `sample.py` reads any checkpoint of the chain; a pre-training checkpoint needs the model config of its preset.
- Your small model already writes grammatical stories that end with `<|endoftext|>`; bf16 weights change its predictions by a KL of 0.0003 nats.

Next: [Chapter 6 — KV cache, rolling buffer and attention sinks](06-kv-cache.md).
