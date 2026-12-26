# Chapter 4 — Generating stories

> You will turn a checkpoint into text: how sampling works, what temperature and top-k do to the odds, how the two generators in this repo differ, and how to load and test the model you pre-train on the DGX.

**Time:** ~35 min reading, ~5 min running.  **Prerequisite:** [Chapter 3 — Pre-training](03-pre-training.md).

## Why this matters

A loss of 2.0 tells you the model is good at predicting the next token, but it does not tell you whether its stories make sense. Generating text is how you see what it learned. It is also the inner loop of everything after this chapter: SFT evaluation, the reward model's data, and every PPO and GRPO step generate text with the same sampling code. If you understand sampling here, the alignment chapters become much easier.

## The idea

The model never writes a story directly. Given a sequence of tokens, it outputs one score (a **logit**) per vocabulary token for the next position. **Generation** is a loop:

1. Run the model on the tokens so far and keep only the logits of the last position.
2. Turn the logits into probabilities with softmax.
3. Pick one token from those probabilities.
4. Append it and repeat, until you have enough tokens or the model emits the end-of-text token.

This is called **autoregressive** generation: each new token depends on all the tokens before it, including the ones the model just wrote. Step 3 is where the choices are:

- **Greedy decoding** always picks the most likely token. It is repeatable but tends to loop and repeat itself.
- **Sampling** draws a token at random in proportion to its probability, so every run gives a different story.
- **Temperature** divides the logits before softmax. Below 1 it sharpens the distribution towards the top choices; above 1 it flattens it towards randomness. Temperature 0 is greedy decoding in the limit.
- **Top-k** keeps only the k highest-scoring tokens and sets the rest to minus infinity, so a rare, odd token can never be drawn.

From Chapter 2 you know that every story in the training data ends with `<|endoftext|>` (id 50256). A well-trained model learns to emit it when a story is finished. Whether generation **stops** there is a choice made by the generator, not by the model.

## Code tour

### The notebook: `03_inference.ipynb`

[`03_inference.ipynb`](../03_inference.ipynb) builds the model, loads the tokenizer and the checkpoint, then generates from five prompts. Cells 0 and 2 build the model:

```python
from architecture import model_config, Gemma3Model
import torch
...
model_config["dtype"] = torch.bfloat16
torch.manual_seed(123)
model = Gemma3Model(model_config)  # re-create the model with same config
```

`from architecture import model_config` reads `config/model_config.json` at that moment and hands the notebook its own fresh dict (see `__getattr__` in [`architecture/__init__.py`](../architecture/__init__.py)), so setting `"dtype"` here cannot affect any other code. Scripts use the explicit form, `load_model_config()` from [`core/config.py`](../core/config.py).

The notebook keeps the original bf16 weights for inference. That is fine here: Chapter 3's fp32 rule is about **training**, where tiny updates must not round away. For inference nothing is updated, and `load_state_dict` converts the fp32 checkpoint to bf16 as it copies. You will check below that the predictions barely change.

Cell 3 loads the GPT-2 tokenizer (`tiktoken.get_encoding("gpt2")`). Cell 4 is where two of the fixes from `FIXES.md` live:

```python
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")  # FIX: Apple GPU
best_model_params_path = "data/models/best_model_params.pt"  # FIX: the path 02_pre_training.py saves to
model.load_state_dict(torch.load(best_model_params_path, map_location=torch.device(device))) # load best model states
model = model.to(device)
```

The original loaded `data/models/gpt2_tokenizer/best_model_params.pt`, a path the training script never writes, and never moved the model or the prompts to the GPU. Cells 5 to 9 each encode one prompt, move it to `device`, and call `model.generate(context, 200)`.

The outputs saved in the notebook come from the original author's model, trained before the end-of-text fix. Read them and you will see the problem that fix solves: one story runs straight into the next with no break, for example "...with the useful pumpkin.Ducky was a happy three year old." The old model had never seen where a story ends.

### `Gemma3Model.generate`

The model's own sampler is in [`architecture/gemma3.py`](../architecture/gemma3.py) (docstring left out):

```python
@torch.no_grad()
def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
    ctx_len = self.cfg["context_length"]
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
        logits, _ = self(idx_cond)  # targets=None by default
        idx_next = sample_next(logits[:, -1, :], temperature, top_k).unsqueeze(1)
        idx = torch.cat((idx, idx_next), dim=1)
        if eos_id is not None:
            finished = finished | (idx_next.squeeze(1) == eos_id)
            if bool(finished.all()):
                break
    return idx
```

It is the four-step loop from above; step 3 is `sample_next` from [`core/sampling.py`](../core/sampling.py), shown in the next section. Five properties worth knowing:

- **No KV cache.** Each new token re-runs the model on the **whole** sequence. A KV cache would store each layer's keys and values for the tokens already processed, so only the new token needs computing. Without one, the cost of each step grows with the length, and long generations slow down.
- **End-of-text stop only if you ask.** With the default `eos_id=None` it always produces exactly `max_new_tokens` tokens; when the model emits `<|endoftext|>` it just keeps going and starts a new story. Pass `eos_id=50256` and it stops once **every** row has produced that token. In a batch, rows that finish first keep sampling until the last one is done.
- **Defaults: temperature 1.0, no top-k.** The notebook calls it with these defaults, which is pure sampling from the full 50,257-token distribution, exactly as the original code did.
- **`temperature=0` means greedy.** `sample_next` returns the `argmax` instead of dividing by zero.
- **One prompt length per batch.** `idx` is a single tensor, so several prompts must have the same length.

Sampling happens in the logits' own dtype (bf16 for the notebook's bf16 model). The `context_length` crop (32,768 for the full config) never triggers for 200-token stories.

### `core/sampling.py` and `alignment/rl/sampling.py`

Both generators in the repo share one sampling step, [`core/sampling.py`](../core/sampling.py) (`sample_next`):

```python
def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
```

Temperature 0 is handled as greedy, and `masked_fill` returns a new tensor instead of editing the logits in place.

The alignment stages need batches of prompts with different lengths and generations that stop at the end of **each** story. [`alignment/rl/sampling.py`](../alignment/rl/sampling.py) provides both without changing the model. Its own `sample_next` calls the shared one on `logits.float()`, so the alignment stages always sample in fp32. Its `generate(model, prompts, max_new_tokens, temperature, top_k, eos_id, ctx)` takes a **list** of prompts (lists of token ids). It **right-pads** them into one tensor: each prompt starts at position 0 and padding fills the end. The module's docstring shows the layout:

```text
row 0: [p p p t t . . .]   <- reads logits at index 4, writes the new token at index 5
row 1: [p p p p p p t .]   <- reads logits at index 6, writes the new token at index 7
```

Each row keeps its own `lengths` entry and reads the logits at its own last real token. Because attention is causal (a position only looks left), real tokens never see the padding to their right, so each row gets exactly the result it would get alone. A `done` flag per row records whether it has produced `eos_id` (default `EOS_ID` = 50256 from [`alignment/data/instruct.py`](../alignment/data/instruct.py)); a finished row stops growing at once, and the loop ends early once every row is done. It returns only the **new** tokens for each prompt, ending with `eos_id` if the row finished. It also refuses a prompt plus `max_new_tokens` longer than `context_length`.

### Loading `best_model_params.pt`

`02_pre_training.py` saves a bare `state_dict`: a dictionary from parameter names to tensors, with no record of the config. To load it you must build a model of the same shape first, from the same `config/model_config.json`. There are two ways in this repo:

- The notebook way: `Gemma3Model(model_config)`, then `model.load_state_dict(torch.load(path, map_location=device))`.
- [`alignment/models/checkpoints.py`](../alignment/models/checkpoints.py) (`load_pretrained(path, model_config_path)`): reads the config you name, builds the model with fp32 weights, loads the weights and returns `(model, model_config)` on the CPU. The alignment scripts use this.

If the shapes do not match, `load_state_dict` refuses. Loading the Chapter 3 tiny checkpoint into the full config with `load_pretrained` fails with `Missing key(s) in state_dict: "blocks.2.att.W_query.weight", ...` (the tiny model has 2 layers, not 18) and `size mismatch for tok_emb.weight: copying a param with shape torch.Size([50257, 64]) from checkpoint, the shape in current model is torch.Size([50257, 640])`. Settings that do not change any weight's shape are **not** checked: the untrained stand-in (context length 256) loads without complaint into a config with context length 1024. Keep the training config next to the checkpoint.

## Run it

No trained 270M checkpoint exists yet: you will produce it on the DGX (Chapter 3). So this section uses two small stand-ins, and their text is meant to look bad:

- **The untrained stand-in**: a 2-layer, 64-wide model whose loss is about 10.8 (= ln 50257), so it is no better than random. It shows that the pipeline runs; its text means nothing.
- **The Chapter 3 tiny run**: the same shape, trained for 400 micro-batches in the scratch copy, with a validation loss of about 8.34. Still gibberish, but it has started to learn TinyStories words and punctuation.

### Temperature and top-k on toy logits

Five candidate words with fixed scores, run from the repo root with `PYTHONPATH=. .venv/bin/python toy_logits.py`:

```python
import torch
from core.sampling import sample_next

words  = ["dog", "cat", "ball", "tree", "moon"]
logits = torch.tensor([[3.0, 2.5, 1.0, 0.5, -1.0]])   # the model's scores for the next word

def show(label, l):
    p = torch.softmax(l, dim=-1)[0]
    print(f"{label:18s}" + "  ".join(f"{w}={x:.3f}" for w, x in zip(words, p.tolist())))

for t in (0.5, 1.0, 2.0):
    show(f"temperature {t}", logits / t)

kth = torch.topk(logits, 2).values[:, -1:]               # top-k = 2: keep the 2 best scores
show("top-k 2, temp 1.0", logits.masked_fill(logits < kth, float("-inf")))

torch.manual_seed(0)
draws = [words[sample_next(logits, temperature=1.0)[0]] for _ in range(1000)]
print("1000 draws at temp 1.0:", {w: draws.count(w) for w in words})
print("temperature 0 (greedy):", words[sample_next(logits, temperature=0)[0]])
```

```text
temperature 0.5   dog=0.718  cat=0.264  ball=0.013  tree=0.005  moon=0.000
temperature 1.0   dog=0.543  cat=0.329  ball=0.073  tree=0.045  moon=0.010
temperature 2.0   dog=0.389  cat=0.303  ball=0.143  tree=0.112  moon=0.053
top-k 2, temp 1.0 dog=0.622  cat=0.378  ball=0.000  tree=0.000  moon=0.000
1000 draws at temp 1.0: {'dog': 531, 'cat': 325, 'ball': 73, 'tree': 63, 'moon': 8}
temperature 0 (greedy): dog
```

Read it row by row. At temperature 0.5, "dog" takes 72% and "moon" practically vanishes. At 2.0 even "moon" gets 5%. Top-k 2 removes everything but "dog" and "cat" and shares the probability between them in the same ratio as before. 1,000 random draws land close to the temperature-1.0 probabilities. Temperature 0 simply returns the best word.

### Greedy decoding with `temperature=0`

This script loads a checkpoint with `load_pretrained`, moves it to the device named on the command line, and decodes 12 tokens greedily three times: twice with `model.generate`, once with the alignment sampler.

```python
prompt = enc.encode_ordinary("Once upon a time")
context = torch.tensor([prompt], device=device)
a = model.generate(context, 12, temperature=0)[0, len(prompt):].tolist()
b = model.generate(context, 12, temperature=0)[0, len(prompt):].tolist()
c = generate(model, [prompt], max_new_tokens=12, temperature=0)[0]
print(f"[{device}] model.generate twice identical: {a == b}; same as alignment greedy: {a == c}")
print(f"[{device}] {enc.decode(prompt + a)!r}")
```

```bash
for d in cpu mps; do PYTHONPATH=. .venv/bin/python greedy_demo.py <best_model_params.pt> <model_config.json> $d; done
```

On **the tiny untrained stand-in model, to show the pipeline runs; its text means nothing**:

```text
[cpu] model.generate twice identical: True; same as alignment greedy: True
[cpu] 'Once upon a time PixeloffTurkishhovahatorial 51 Leon preferences accumulate Best attendants Rear'
[mps] model.generate twice identical: True; same as alignment greedy: True
[mps] 'Once upon a time PixeloffTurkishhovahatorial 51 Leon preferences accumulate Best attendants Rear'
```

On the Chapter 3 tiny run:

```text
[cpu] model.generate twice identical: True; same as alignment greedy: True
[cpu] 'Once upon a time, she was a time, she was a time, she'
[mps] model.generate twice identical: True; same as alignment greedy: True
[mps] 'Once upon a time, she was a time, she was a time, she'
```

Greedy decoding is repeatable, gives the same tokens through both generators and on both devices, and shows its known weakness at once: the slightly trained model falls into a loop (", she was a time"). That is why stories are normally sampled.

### The notebook's code on the Chapter 3 model

Cells 0, 2, 3, 4 and 5 of the notebook, unchanged, saved as one script and run inside the Chapter 3 scratch copy (`$REPO` and `$RUN` as in Chapter 3). Its `config/model_config.json` is the tiny one and its `data/models/best_model_params.pt` comes from the tiny run:

```bash
cd $RUN/repo
PYTHONPATH=. $REPO/.venv/bin/python path/to/notebook_cells.py
```

```text
<All keys matched successfully>
Once upon a time there was a pumpkin.mode ApplicationLinks paper analyzing topped Make 288MissionAndre Assassins vendors successorspower suit upper Senate Meow Serving RosenthalPrem ...
```

The load works (every key matched), and generation runs for 200 tokens. The text is gibberish from a barely-trained model, and it draws from the whole GPT-2 vocabulary (names, politics, code) rather than story words. The next snippet shows why, and it also checks the bf16 shortcut from the code tour. It loads the same weights into an fp32 model and a bf16 model and compares their next-token probabilities after "Once upon a time there was a pumpkin. It was" (run it in the same folder, the same way):

```python
import torch, tiktoken
from architecture import model_config, Gemma3Model
enc = tiktoken.get_encoding("gpt2")
device = "mps" if torch.backends.mps.is_available() else "cpu"
state = torch.load("data/models/best_model_params.pt", map_location=device)
models = {}
for dt in (torch.float32, torch.bfloat16):
    m = Gemma3Model({**model_config, "dtype": dt}); m.load_state_dict(state); models[dt] = m.to(device).eval()
x = torch.tensor([enc.encode_ordinary("Once upon a time there was a pumpkin. It was")], device=device)
with torch.no_grad():
    p32 = torch.softmax(models[torch.float32](x)[0][0, -1].float(), -1)
    p16 = torch.softmax(models[torch.bfloat16](x)[0][0, -1].float(), -1)
for name, p in (("fp32 weights", p32), ("bf16 weights", p16)):
    top = torch.topk(p, 5)
    print(f"{name}: top-5 " + ", ".join(f"{enc.decode([i])!r} {v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
    print(f"   probability mass outside the top 50 tokens: {1 - torch.topk(p, 50).values.sum().item():.2f}")
print(f"KL(fp32 || bf16) = {(p32 * (p32.log() - p16.log())).sum().item():.4f} nats")
```

```text
fp32 weights: top-5 ' a' 0.003, ',' 0.002, ' sad' 0.001, ' so' 0.001, ' there' 0.001
   probability mass outside the top 50 tokens: 0.96
bf16 weights: top-5 ' a' 0.003, ',' 0.002, ' sad' 0.001, ' so' 0.001, ' there' 0.001
   probability mass outside the top 50 tokens: 0.96
KL(fp32 || bf16) = 0.0000 nats
```

Two lessons. First, bf16 weights give the same predictions as fp32 to four decimals (KL, the Kullback-Leibler divergence, measures how different two distributions are; 0 means identical), so the notebook's bf16 inference is fine. Second, this young model still puts 96% of its probability **outside** its 50 favourite tokens. Its top choices (" a", ",", " sad", " so", " there") are already story words, but with no top-k, 96% of draws come from the long tail. Top-k cuts that tail off.

### The two generators side by side

This script loads any `02_pre_training.py` checkpoint with `load_pretrained`, then samples with temperature 1.0 and top-k 50 three ways: `model.generate` on one prompt, the alignment `generate` on a batch of two prompts of different lengths, and `model.generate` again with `eos_id`. The core of it (argument parsing and the timing line left out):

```python
from alignment.models.checkpoints import load_pretrained
from alignment.rl.sampling import generate
from alignment.data.instruct import EOS_ID
...
model, cfg = load_pretrained(ckpt, cfg_path)
model = model.to(device).eval()
torch.manual_seed(42)

# 1) Gemma3Model.generate: one prompt, always exactly max_new_tokens new tokens
context = torch.tensor([enc.encode_ordinary("Once upon a time there was a pumpkin.")], device=device)
y = model.generate(context, 25, temperature=1.0, top_k=50)
print("model.generate ->", y.shape[1] - context.shape[1], "new tokens:")
print(repr(enc.decode(y[0].tolist())))

# 2) alignment.sampling.generate: a batch of prompts of different lengths, stops at eos_id
prompts = [enc.encode_ordinary("Once upon a time"), enc.encode_ordinary("A little girl went to the woods")]
responses = generate(model, prompts, max_new_tokens=25, temperature=1.0, top_k=50, eos_id=eos_id)
for p, r in zip(prompts, responses):
    print(f"  prompt {len(p)} tokens -> {len(r)} new, ends with eos: {bool(r) and r[-1] == eos_id}")
    print("  ", repr(enc.decode(p + r)))

# 3) Gemma3Model.generate with eos_id: stops once every row has produced it
y = model.generate(context, 25, temperature=1.0, top_k=50, eos_id=eos_id)
new = y[0, context.shape[1]:].tolist()
print(f"model.generate(eos_id={eos_id}) -> {len(new)} new tokens, ends with eos: {new[-1] == eos_id}")
print(repr(enc.decode(y[0].tolist())))
```

Run it with the checkpoint and config as arguments: `PYTHONPATH=. .venv/bin/python generate_demo.py <best_model_params.pt> <model_config.json> [eos_id]`. First on **the tiny untrained stand-in model, to show the pipeline runs; its text means nothing**:

```text
model.generate -> 25 new tokens:
'Once upon a time there was a pumpkin.istar confirming Tyler overcl� Brookings confessParam tro somewhereuctor FiberLadyutral miracle Han curator soakudden horrifying rally cooledPOST1999 parliament'
sampling.generate (eos_id=50256) took 0.37 s
  prompt 4 tokens -> 25 new, ends with eos: False
   'Once upon a time docker removing Dinopleasant guys Cascade praising Seasons sluggish Vaughidental overarching manage althoughancel Hendersoncollar echoed cheering Legislature franch wanna joked merging NYPD'
  prompt 7 tokens -> 25 new, ends with eos: False
   'A little girl went to the woods installeduraibytes inspiresCorptin LO miscon misogyny seized Spielbergacks erraticaurus underwater Kinect Git Cran exists ignoreourt hydraulic GOP TECHhips'
model.generate(eos_id=50256) -> 25 new tokens, ends with eos: False
'Once upon a time there was a pumpkin. Gillespie Turkey freshwater Donkey Makoto SinclairossibilityApr fanbasemy★★ 1957tube ExportLINE Porsche cynicals dead Geral SkiUnknown 424iz Cabrera'
```

Random weights give random tokens, even with top-k 50 (an untrained model's top 50 are arbitrary). Now the **Chapter 3 tiny run** (400 micro-batches, validation loss about 8.34, still gibberish):

```text
model.generate -> 25 new tokens:
'Once upon a time there was a pumpkin.<|endoftext|> teacher He\'s by a small water they w,"<|endoftext|> broken ball\n much here The\n\nThe closed years cat scissors'
sampling.generate (eos_id=50256) took 0.18 s
  prompt 4 tokens -> 25 new, ends with eos: False
   "Once upon a time! snow a they decided his friends This itL friend they noticed was youMom mess saw there're looking. play was."
  prompt 7 tokens -> 25 new, ends with eos: False
   'A little girl went to the woods€\n kitchen enjoyed mess head gold said able She for toys it. are. play water decided funny saw that. His.'
model.generate(eos_id=50256) -> 25 new tokens, ends with eos: False
'Once upon a time there was a pumpkin. Even fast" under dirt the thanked the said dress his a blue blue." for Mom they andopard but blue their garden ground'
```

After only 400 tiny micro-batches, top-k 50 already gives TinyStories words ("snow", "Mom", "toys", "garden", "ball"). The model has also learned that `<|endoftext|>` tends to follow a full stop: in the first sample it produced it right after the prompt's "pumpkin.". Without `eos_id`, `model.generate` printed the token as text and kept going, twice. In the third sample, with `eos_id=50256`, the model happened not to produce the token within 25 tokens, so it ran to the limit.

## Experiments

**Watch the stop rules work.** The tiny model rarely emits `<|endoftext|>` inside a 25-token window, so pretend the full stop is the end token. GPT-2 encodes "." as id 13; pass it as the third argument:

```bash
PYTHONPATH=. .venv/bin/python generate_demo.py $RUN/repo/data/models/best_model_params.pt $RUN/repo/config/model_config.json 13
```

```text
model.generate -> 25 new tokens:
'Once upon a time there was a pumpkin.<|endoftext|> teacher He\'s by a small water they w,"<|endoftext|> broken ball\n much here The\n\nThe closed years cat scissors'
sampling.generate (eos_id=13) took 0.17 s
  prompt 4 tokens -> 22 new, ends with eos: True
   "Once upon a time! snow a they decided his friends This itL friend they noticed was youMom mess saw there're looking."
  prompt 7 tokens -> 14 new, ends with eos: True
   'A little girl went to the woods€\n kitchen enjoyed mess head gold said able She for toys it.'
model.generate(eos_id=13) -> 17 new tokens, ends with eos: True
'Once upon a time there was a pumpkin. play took own Ben�Sorry easy didn his<|endoftext|> homeLook foot game sighed question.'
```

Same seed, so the first sample and the batch are the same as in the previous run up to the first full stop. In the batch, each row stopped at its own first "." (after 22 and 14 new tokens) while the other row kept going, and the batch ended once both were done. `model.generate(eos_id=13)` also stopped at its first ".", after 17 tokens; along the way it produced a real `<|endoftext|>` and carried on, because only id 13 counted as the stop here. With the real model and `eos_id=50256`, both generators stop at the end of a story in the same way.

**Generation time without a KV cache.** The notebook's call, `model.generate(context, 200)`, on the full config with random bf16 weights on this Mac's GPU, timed twice after a warm-up, then once with 400 tokens:

```text
mps: 200 new tokens in 3.0 s (15 ms per token on average)
mps: 200 new tokens in 3.1 s (15 ms per token on average)
mps: 400 new tokens in 7.9 s (20 ms per token on average)
```

Twice the tokens took more than twice as long (7.9 s against about 3 s), because every step re-runs the model on a longer sequence (and the Apple GPU also prepares kernels for each new sequence length the first time it sees it). This is why the alignment stages, which generate many 256-token responses per step, spend most of their time sampling.

## Exercises

1. You want the same story every time you run a prompt. Which arguments do you use, and which generators support them?
2. With the toy logits, what would top-k 1 give, and how does it compare with temperature 0?
3. Why can `alignment/rl/sampling.py` batch prompts of different lengths with right-padding and no attention mask, and still give each row the same result as running it alone?
4. The DGX-trained model generates `"...and they all lived happily.<|endoftext|>Once upon a time, there was..."` from the notebook's `model.generate(context, 200)`. Is the model broken? How do you make it stop at the end of the story?
5. You load `best_model_params.pt` and get `size mismatch for tok_emb.weight`. What happened?

<details><summary>Answer</summary>

1. `temperature=0` (greedy decoding). Both generators support it, because both use `sample_next` from `core/sampling.py`, which returns the `argmax` for temperature 0: `model.generate(context, n, temperature=0)` or `generate(model, [prompt_ids], n, temperature=0)` from `alignment/rl/sampling.py`. The greedy demo above shows both give the same tokens. Expect repetition from greedy text. (Setting `torch.manual_seed` before sampling also makes a sampled story repeatable, but only on the same machine and settings.)
2. Top-k 1 keeps only "dog", so softmax gives it probability 1.0 and every draw is "dog". That is the same choice as greedy decoding (temperature 0), reached by masking instead of `argmax`.
3. Attention is causal: position i only looks at positions 0 to i. With right-padding, all padding sits to the right of every real token, so no real token ever attends to padding. Each row reads its logits at its own last real position (`lengths - 1`) and writes the new token right after it, so the padding never influences any row.
4. No, that is the expected behaviour. The model ended the story correctly with `<|endoftext|>`, and with the default `eos_id=None`, `model.generate` has no stop rule, so it kept sampling and began a new story. Call `model.generate(context, 200, eos_id=50256)`, use the alignment `generate` (which stops at 50256 by default), or cut the text at the first `<|endoftext|>`.
5. The model was built from a different `config/model_config.json` than the one used in training (the code-tour example loaded the tiny 64-wide checkpoint into the 640-wide full config). `best_model_params.pt` stores only tensors, not the config, so you must build the model from the same config the training run used.

</details>

## On this Mac / on the DGX

**This Mac.** The notebook picks `mps` and runs comfortably: 200 new tokens with the full 164.7M-parameter config took about 3 s (measured with random weights; trained weights take the same time). Generating is far cheaper than training, so you can copy `data/models/best_model_params.pt` back from the DGX and explore it here.

**The DGX.** When the pre-training run from Chapter 3 finishes, `data/models/best_model_params.pt` is your model. Open `03_inference.ipynb` (it picks `cuda` there) and run all cells, or call `load_pretrained("data/models/best_model_params.pt", "config/model_config.json")` from `alignment.models.checkpoints` in your own script. The notebook's saved outputs will be replaced by your model's.

What good output should look like (judge your own samples; nothing here was produced by a trained model):

- The continuation reads as a simple children's story: short sentences, a few named characters, plain vocabulary, mostly correct grammar, and something that happens.
- It stays roughly on topic with the prompt, and pronouns and names stay consistent for a few sentences.
- A finished story is followed by `<|endoftext|>`. With the notebook's `model.generate(context, 200)` you will often see that marker and then the start of a new, unrelated story, usually "Once upon a time..."; with `eos_id=50256`, or with the alignment `generate`, the output stops at the marker.
- Some mistakes are normal for a model this size trained on 1.3 passes of TinyStories: an odd word choice, a plot that drifts, a sentence that does not quite follow.

Signs of a problem: text that never produces `<|endoftext|>` and runs one story into another without the marker (old data prepared before the end-of-text fix), or text that looks like the tiny run above (the wrong checkpoint, or training that stopped very early; check the validation loss in the training log).

## Recap

- Generation is a loop: run the model, take the last position's logits, turn them into probabilities, pick a token, append, repeat.
- Temperature reshapes the distribution (below 1 sharper, above 1 flatter); top-k removes all but the k best tokens; temperature 0 means greedy, and greedy text tends to loop.
- Both generators share `sample_next` in `core/sampling.py`.
- `Gemma3Model.generate` has no KV cache, samples from the full vocabulary by default, and stops early only if you pass `eos_id` (and only once every row has produced it).
- `alignment/rl/sampling.py` samples in fp32, batches prompts of different lengths with right-padding, and stops each row at `<|endoftext|>` on its own; the alignment stages use it.
- `best_model_params.pt` is a bare `state_dict`: build the model from the same `config/model_config.json`, then load it (the notebook way or `load_pretrained`); bf16 weights are fine for inference.
- A trained model ends its stories with `<|endoftext|>`; the stand-in outputs in this chapter are gibberish by design and say nothing about the real model.

Next: [Chapter 5 — Supervised fine-tuning](05-sft.md).
