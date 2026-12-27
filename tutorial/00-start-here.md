# Chapter 0 — Start here

> By the end of this chapter you know what this repository builds, how its thirteen chapters chain together, and you have a working environment on a Mac or a Linux NVIDIA machine that passes all the tests.

**Time:** ~25 min reading, ~10 min running.  **Needs:** a fresh clone of the repository, Python and PyTorch basics (`nn.Module`, autograd, optimizers, a training loop). No earlier outputs.

## Why this matters

This repository is a from-scratch PyTorch implementation of Google DeepMind's Gemma 3 270M architecture, trained from random weights on TinyStories, a dataset of about two million short stories written in simple English. Scripts `01`–`03` are the baseline: prepare the data, pre-train, and generate stories. Scripts `04`–`08` add the stages that turn a story generator into a model that follows instructions and is tuned by a reward signal: supervised fine-tuning (SFT), a reward model, PPO, GRPO, and an evaluation that compares them.

The tutorial walks through all of it on this one codebase. Every idea is a few lines of code you can open, run and change, and every chapter's commands run as written from a fresh clone: nothing depends on files outside the repository. A handful of bugs in the original code were fixed on purpose; [FIXES.md](../FIXES.md) lists each one and this chapter summarises them, so you know which behaviour is original and which is new.

## The idea

Modern chat models are built in three stages, and each stage starts from the weights the previous one saved.

1. **Pre-training.** The model reads a large amount of text and learns to predict the next token. Here: TinyStories, 474 million GPT-2 tokens. The result writes stories but cannot follow instructions.
2. **Supervised fine-tuning (SFT).** The model trains on prompt and response pairs, with the loss on the response only. Here: TinyStories-Instruct prompts ("Write a story. Words: ... Summary: ...") followed by a story.
3. **RLHF (reinforcement learning from human feedback).** A reward model learns to score responses; the policy then trains to raise that score while a KL penalty keeps it close to the SFT model. Here: PPO and GRPO, with a reward model trained on automatically built preference pairs.

### One chain of files

The tutorial is one chain. You pre-train your own model, fine-tune it, train a reward model on it, align it with PPO and GRPO, and evaluate the result. Each stage reads the files the previous stage wrote under `runs/tutorial/$SIZE/`, where `$SIZE` is a size preset (below). The folder is ignored by git, and the scripts' default folder `data/models/` is never touched by the tutorial.

**Figure:** The tutorial's chain of stages, the script that runs each one and the file it leaves in `runs/tutorial/$SIZE/`

```mermaid
flowchart TD
    hf["TinyStories (Hugging Face)"]
    bins["data/processed_datasets/train.bin, validation.bin"]
    pre["pretrain/best_model_params.pt"]
    inst["data/instruct/TinyStories-Instruct (downloaded on first use)"]
    sft["sft/sft_model.pt"]
    rm["reward_model/reward_model.pt"]
    ppo["ppo/ppo_policy.pt"]
    grpo["grpo/grpo_policy.pt"]
    ev["eval/eval_results.json"]
    hf -->|"01_data_preparation.py"| bins
    bins -->|"02_pre_training.py"| pre
    pre -->|"04_sft.py"| sft
    inst --> sft
    sft -->|"05_reward_model.py"| rm
    sft -->|"06_ppo.py"| ppo
    rm --> ppo
    sft -->|"07_grpo.py"| grpo
    rm --> grpo
    ppo -->|"08_evaluate.py"| ev
    grpo --> ev
    rm --> ev
```

If you skip a chapter, or delete its outputs, [`tutorial/code/rebuild.py`](code/rebuild.py) replays the earlier stages with exactly the commands the chapters show, and skips every stage whose output already exists. Every chapter that needs earlier outputs starts its "Run it" section with a "Before you start" block that calls it.

### The thirteen chapters

Chapters 1 and 2 build the model on paper and in code before any training; Chapter 4 trains it, and every chapter after that reads what an earlier one wrote. Chapter 7 (Mixture of Experts) is a side branch: it trains a second model on the same data and budget, and the alignment chapters continue from the dense model of Chapter 4.

**Figure:** The reading order of the chapters; arrows mean "uses what the earlier chapter built or wrote"

```mermaid
flowchart TD
    c0["0 Start here: setup, presets, checker"]
    c1["1 Foundations: attention from first principles"]
    c2["2 The Gemma 3 architecture"]
    c3["3 Tokenizers and data: train.bin, validation.bin"]
    c4["4 Pre-training: pretrain/"]
    c5["5 Generating stories"]
    c6["6 KV cache, rolling buffer, attention sinks"]
    c7["7 Mixture of Experts: moe/ (side branch)"]
    c8["8 Supervised fine-tuning: sft/"]
    c9["9 The reward model: reward_model/"]
    c10["10 RLHF with PPO: ppo/"]
    c11["11 RLHF with GRPO: grpo/"]
    c12["12 Evaluation and the full runs: eval/"]
    c0 --> c1 --> c2 --> c3 --> c4 --> c5 --> c6
    c4 --> c7
    c6 --> c8 --> c9 --> c10 --> c11 --> c12
```

**Table:** The roadmap: what each chapter builds and the folder it writes under `runs/tutorial/$SIZE/`

| # | Chapter | What you build or learn | Writes |
|---|---|---|---|
| 0 | [Start here](00-start-here.md) | The pipeline, the size presets, a working environment, the tests, the tutorial checker and CI | nothing |
| 1 | [Foundations: attention from first principles](01-foundations.md) | Embeddings and positions, attention by hand, the causal mask, multi-head and grouped-query attention, the feed-forward, LayerNorm vs RMSNorm, residuals, one block, in plain PyTorch | `foundations/` (one figure) |
| 2 | [The Gemma 3 architecture](02-architecture.md) | `Gemma3Model` layer by layer, checked against Chapter 1's hand-built attention; attention heatmaps | `architecture/` |
| 3 | [Tokenizers and data](03-tokenizers-and-data.md) | Bytes vs BPE, GPT-2 tokens, end-of-text, the `.bin` files, batches | `data/processed_datasets/` |
| 4 | [Pre-training your model](04-pre-training.md) | The presets, the training loop, precision modes, the learning-rate schedule, resume, logging | `pretrain/` |
| 5 | [Generating stories](05-generation.md) | Temperature, top-k, top-p, `generate`, `sample.py` on your checkpoint | nothing new |
| 6 | [KV cache, rolling buffer and attention sinks](06-kv-cache.md) | Incremental decoding, memory arithmetic, measured speed-ups | nothing new |
| 7 | [Mixture of Experts](07-mixture-of-experts.md) | Router, load balancing, an MoE model trained on the same budget as Chapter 4 | `moe/` |
| 8 | [Supervised fine-tuning](08-sft.md) | The instruction template, the masked loss, exact match and token F1 | `sft/` |
| 9 | [The reward model](09-reward-model.md) | Preference pairs, the Bradley–Terry loss, per-type accuracy, the "longer wins" shortcut | `reward_model/` |
| 10 | [RLHF with PPO](10-ppo.md) | Rollouts, KL, GAE, clipped losses, the value head, reward hacking | `ppo/` |
| 11 | [RLHF with GRPO](11-grpo.md) | Group advantages, the k3 KL estimate, comparison with PPO | `grpo/` |
| 12 | [Evaluation, and the full runs](12-evaluation.md) | The metrics side by side, reward hacking, the full 270M chain on a large GPU | `eval/` |

### Size presets and `SIZE`

The model and every stage's settings come from a size preset, a folder of seven JSON files in [`config/sizes/`](../config/sizes/) (model, pre-training, SFT, reward model, PPO, GRPO, evaluation). Every command in the tutorial reads `config/sizes/$SIZE/...` and writes `runs/tutorial/$SIZE/...`, so one variable switches the whole tutorial between sizes. The numbers below are from [config/README.md](../config/README.md).

**Table:** The three size presets in `config/sizes/` and what each is for

| Preset | Model | Pre-training | Meant for |
|---|---|---|---|
| `tiny` | 2 layers, width 64, 4 query heads of 16, 1 key/value head, window 32 (6.5M parameters) | 400 micro-batches of 4 x 128 tokens | the tutorial checker and CI: the whole chain in minutes, even on a CPU |
| `small` | 6 layers (5 sliding + 1 global), width 256, 4 query heads of 64, 1 key/value head, window 128 (30.3M parameters) | 5,000 micro-batches of 8 x 512 tokens | the tutorial's default: a laptop GPU |
| `full` | the real Gemma 3 270M shape: 18 layers, width 640 (164.7M parameters with the GPT-2 vocabulary) | the shipped run, 150,000 x 8 x 512 | a large GPU such as the DGX GB10 or an RTX 4090 |

Every chapter sets `SIZE=${SIZE:-small}`: it keeps a `SIZE` you exported and otherwise uses `small`. To go through everything quickly, run `export SIZE=tiny` once in your shell before you start. Chapter 4 shows how to make a preset of your own.

### Glossary

- **Token:** an integer id for a piece of text; the GPT-2 tokenizer used here has 50,257 of them.
- **Embedding:** a learned vector per token id, looked up from a table.
- **Attention:** the operation that lets each position read information from earlier positions, weighted by how well a query matches each key (Chapter 1).
- **Residual stream:** the running vector of each position that every layer reads from and adds to.
- **Logits:** the raw scores the model outputs for every token in the vocabulary, before softmax.
- **Context window (`block_size`):** the number of tokens the model sees at once during training.
- **Micro-batch:** one forward and backward pass; gradients from several micro-batches are summed before one optimizer update (gradient accumulation).
- **Autocast:** a PyTorch context that runs chosen operations in a lower precision such as bfloat16, without changing how weights are stored.
- **Master weights:** a float32 copy of the parameters that the optimizer updates, even when the forward pass runs in bfloat16.
- **KV cache:** the keys and values of past tokens kept during generation so they are not recomputed (Chapter 6).
- **Mixture of Experts (MoE):** a layer with several feed-forward "experts" and a router that sends each token to a few of them (Chapter 7).
- **Policy:** in RLHF, the language model being trained.
- **Reward model:** a network that reads a prompt and a response and outputs one number, higher meaning better.
- **KL penalty:** a cost for drifting away from a reference model's token probabilities.
- **PPO / GRPO:** two reinforcement-learning algorithms that update the policy from sampled responses and their rewards.
- **Preset (`SIZE`):** one folder of `config/sizes/`; `tiny`, `small` or `full`.

## Code tour

The repository, top to bottom:

```
01_data_preparation.py   TinyStoriesPreparer: download, tokenise, write .bin files          (Chapter 3)
02_pre_training.py       PreTrainer: pre-train Gemma3Model, save best_model_params.pt       (Chapter 4)
03_inference.ipynb       load a checkpoint and generate stories                             (Chapter 5)
04_sft.py ... 08_evaluate.py   one trainer class per stage, then the Evaluator              (Chapters 8-12)
sample.py, evaluate_checkpoint.py, visualize_attention.py   look inside any checkpoint      (Chapters 2, 4, 5)
core/            config loading, Runtime (device, precision), RunLogger, atomic save, sampling
block/           attention, feed-forward, RMSNorm, RoPE, transformer block, KV cache      (Chapters 2, 6)
architecture/    Gemma3Model (hidden_states, logits, forward, forward_step, generate)    (Chapter 2)
data_processor/  TinyStoriesPreparer, the tokenizer functions, a byte-level BPE trainer   (Chapter 3)
training/        PreTrainer, MemmapBatcher, LossEstimator, LR schedule, resume           (Chapter 4)
moe/             router, load balancing, MoEGemma3Model                                  (Chapter 7)
alignment/       cli, data/, models/, rl/, trainers/, evaluation/                        (Chapters 8-12)
analysis/        checkpoint loading, perplexity, attention capture, plots                (Chapters 2, 4, 5)
config/          the shipped JSON configs; config/sizes/{tiny,small,full}/ the presets
tests/           the pytest suite, including an end-to-end CPU run of 04-08
tutorial/        the chapters; code/ holds every script they run; check_tutorial.py runs them
```

The numbered scripts are thin entry points: each parses its arguments and calls one class. [ARCHITECTURE.md](../ARCHITECTURE.md) maps every package to its main classes.

### What was fixed in the baseline

Fixes 1–7 each have a test in `tests/test_fixes.py` or `tests/test_resume.py`; fixes 8 and 9 were verified by running the code. The details and the reasoning are in [FIXES.md](../FIXES.md).

**Table:** The nine fixes to the original code, one line each (details in `FIXES.md`)

| # | Fix | One line |
|---|---|---|
| 1 | Master weights in float32 | Weights were stored in bfloat16, so most AdamW updates rounded away; now float32 weights with bfloat16 autocast. The paper's scheme (bf16 weights with an fp32 master copy in the optimizer) is available as `"precision": "bf16_master"` (Chapter 4). |
| 2 | Learning-rate schedule | `min_lr` (5e-4) was above the peak (1e-4) and the scheduler stepped per micro-batch; now `min_lr` 1e-5, stepped per optimizer update. |
| 3 | End-of-text between stories | Stories were concatenated with no separator; now one `<\|endoftext\|>` (id 50256) follows every story. |
| 4 | Apple-silicon GPU | The device was `cuda` or `cpu`; now `cuda`, then `mps`, then `cpu`. The CUDA path is unchanged. |
| 5 | Weights & Biases optional | `wandb.login()` blocked without an account; now W&B is used only when you are logged in, otherwise a local JSONL log. |
| 6 | Resume | Only the best weights were saved; now the full training state, random-number state included, is saved after each evaluation, a rerun continues exactly, and a finished run is marked as finished. |
| 7 | Context length 512 | `block_size` 128 rarely held a whole story; now 512 with batch 8, the same 131,072 tokens per update. |
| 8 | Gradient clipping on float16 | Gradients were clipped before un-scaling (wrong on the float16 path) and the deprecated `torch.cuda.amp.GradScaler` was used; both fixed, no change with bfloat16. |
| 9 | Inference notebook | Wrong checkpoint path and no device placement; both corrected. |

Two things were left alone on purpose: the evaluation schedule of the full run (`eval_iters` 500 is both the interval and the number of batches, which makes evaluation expensive) and the model architecture itself.

### Logging backends

[`core/run_logger.py`](../core/run_logger.py) (`RunLogger`, `choose_backend`) decides where metrics go. Every config file has a `"logger"` key with one of four values:

- `auto` (the default in the pre-training configs): W&B only if the `wandb` package is installed and you are logged in (`WANDB_API_KEY` or `~/.netrc`), otherwise `local`. A run never stops at a login prompt.
- `local`: one JSON object per line in the stage's log file, e.g. `runs/tutorial/$SIZE/pretrain/train_log.jsonl`. The presets' alignment stages use it, so their logs are always where the chapters say.
- `wandb`: Weights & Biases, always, plus the same local JSONL file (every backend writes it, so the chapters' log commands work with W&B too).
- `tensorboard`: the same JSONL file plus TensorBoard event files in a `tensorboard/` folder next to it (`auto` never picks it). View them with `.venv/bin/tensorboard --logdir <that folder>`.

### The tutorial checker and CI

[`tutorial/check_tutorial.py`](check_tutorial.py) proves that the chapters are self-sufficient. It takes every fenced `bash` block of every chapter, in order, and runs them in one bash session per chapter from the repository root (`set -euo pipefail`, a time limit per block, a log per block under `runs/tutorial/check/`), and stops at the first failure. `--size` (default `tiny`) and `--device` are exported as `SIZE` and `DEVICE`, which is why every chapter's setup block uses `${SIZE:-small}` and `${DEVICE:-auto}`. A block marked with an HTML comment `skip-check: <reason>` on the line above its fence is not run; the chapters use it only for commands that recreate your environment, need an NVIDIA GPU, or run for hours. `--fresh` runs everything in a fresh copy of the repository with a freshly created `.venv`, and `--repeat` runs the chain twice and compares every stage's numbers.

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push and pull request: Python 3.12 via uv, CPU-only PyTorch (the default PyPI wheel bundles CUDA and is several GB), `uv pip install -r requirements-dev.txt`, then `ruff check .` and `pytest`. A step that runs the tutorial checker on the `tiny` preset is already written in the file, commented out until the checker is merged.

## Run it

Run every command from the repository root, because the code opens `config/...` and `data/...` with relative paths. The tutorial calls `.venv/bin/python` directly, so you never need to activate the environment.

Every chapter starts with the same setup block. It sets the size preset and the device, keeping any value you exported:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
echo "SIZE=$SIZE DEVICE=$DEVICE"
```

```
SIZE=small DEVICE=auto
```

**Before you start.** Nothing: this chapter creates the environment that every later chapter uses.

**1. Get the code and create the environment.** [uv](https://docs.astral.sh/uv/) creates a virtual environment with Python 3.12 in `.venv`. Clone the repository wherever you like (replace the URL with yours), then create the environment once. Do not rerun `uv venv` later: it replaces `.venv`.

<!-- skip-check: creates the clone and the virtual environment (the checker runs inside an existing one) -->
```bash
git clone <repository-url> gemma3-ppo-rlhf
cd gemma3-ppo-rlhf
uv venv --python 3.12
```

**2. Install the dependencies.** [`requirements.txt`](../requirements.txt) lists what every script needs (torch, tiktoken, numpy, datasets, transformers, wandb, tensorboard, matplotlib and a few more); [`requirements-dev.txt`](../requirements-dev.txt) adds pytest and ruff. uv finds `.venv` in the current folder, so no activation is needed. On a Mac:

```bash
uv pip install -r requirements-dev.txt
```

On this Mac everything was already installed, so uv only checked it:

```
Checked 13 packages in 244ms
```

**On Linux with an NVIDIA GPU** (RTX 4090 on x86-64, or the DGX GB10 on Arm): the default PyPI `torch` wheel for x86-64 Linux already includes CUDA, so the same command works on an RTX 4090 machine. First check that the driver sees the GPU:

<!-- skip-check: needs an NVIDIA GPU and driver -->
```bash
nvidia-smi
uv pip install -r requirements-dev.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and your GPU's name. If it prints `False`, the installed torch is a CPU build: install a CUDA build that matches your driver with the command the selector on pytorch.org gives for Linux, pip and your CUDA version (prefix it with `uv`), then run the check again. On the DGX GB10 the simplest reliable route is NVIDIA's PyTorch container from the NGC catalogue (`nvcr.io/nvidia/pytorch`, the tag NVIDIA's documentation recommends for your DGX software release). Inside it, create the environment with `python -m venv --system-site-packages .venv` so it sees the container's CUDA torch, and install the rest with `.venv/bin/pip install -r requirements-dev.txt`; pip sees that `torch>=2.0.0` is already satisfied and leaves it alone.

**3. Check Python, PyTorch and the GPU.**

```bash
.venv/bin/python -c "
import sys, torch
print('python', sys.version.split()[0], '| torch', torch.__version__)
print('cuda:', torch.cuda.is_available(), '| mps:', torch.backends.mps.is_available())
"
```

```
python 3.12.10 | torch 2.16.0
cuda: False | mps: True
```

`mps` is PyTorch's backend for Apple-silicon GPUs. On an NVIDIA machine you want `cuda: True | mps: False`.

**4. Ask the code which device and precision a run will use.** These are the calls `02_pre_training.py` makes: `TrainingConfig.from_json` reads the preset's pre-training config and `Runtime.resolve` in [`core/runtime.py`](../core/runtime.py) picks the device (`auto` means CUDA, then the Apple GPU, then the CPU):

```bash
.venv/bin/python -c "
from core.config import TrainingConfig
from core.runtime import Runtime
config = TrainingConfig.from_json('config/sizes/$SIZE/training_config.json')
runtime = Runtime.resolve('$DEVICE', config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype, precision=config.precision)
print(runtime.describe(), '| precision:', config.precision, '| logger:', config.logger)
"
```

On the Mac with `DEVICE=auto`, and then with `DEVICE=cpu`:

```
[runtime] device=mps dtype=bfloat16 (weights float32) | precision: autocast | logger: auto
[runtime] device=cpu dtype=float32 (weights float32) | precision: autocast | logger: auto
```

Read the first line as: run on the Apple GPU, autocast the matrix multiplications to bfloat16, keep the weights in float32, and pick the logger automatically. On the CPU nothing is autocast. On an RTX 4090 or the DGX GB10 the line reads `device=cuda dtype=bfloat16 (weights float32)`.

**5. Run the tests.**

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

```
........................................................................ [ 24%]
........................................................................ [ 49%]
........................................................................ [ 73%]
........................................................................ [ 98%]
.....                                                                    [100%]
293 passed in 59.60s
```

`-p no:cacheprovider` stops pytest from writing a `.pytest_cache` folder into the repository. The suite covers every fix, the precision modes, the KV cache, the MoE layer, the tutorial checker itself, and an end-to-end CPU run of scripts 04–08 on a tiny random model. One test in `tests/test_master_weights.py` needs a GPU (CUDA or Apple); on a CPU-only machine pytest reports it as skipped (an `s` in the progress line and `1 skipped` in the summary), which is expected.

**6. See the chain's commands for your preset.** `rebuild.py --print` prints the command of every stage without running anything. These are the exact commands Chapters 4 and 8–12 run:

```bash
.venv/bin/python tutorial/code/rebuild.py --size "$SIZE" --print
```

```
.venv/bin/python 02_pre_training.py --training_config config/sizes/small/training_config.json --model_config config/sizes/small/model_config.json --out_dir runs/tutorial/small/pretrain
.venv/bin/python 04_sft.py --config config/sizes/small/sft_config.json --model_config config/sizes/small/model_config.json --init runs/tutorial/small/pretrain/best_model_params.pt --out runs/tutorial/small/sft/sft_model.pt
.venv/bin/python 05_reward_model.py --config config/sizes/small/reward_config.json --model_config config/sizes/small/model_config.json --sft runs/tutorial/small/sft/sft_model.pt --out runs/tutorial/small/reward_model/reward_model.pt
.venv/bin/python 06_ppo.py --config config/sizes/small/ppo_config.json ... --out runs/tutorial/small/ppo/ppo_policy.pt
.venv/bin/python 07_grpo.py --config config/sizes/small/grpo_config.json ... --out runs/tutorial/small/grpo/grpo_policy.pt
.venv/bin/python 08_evaluate.py --config config/sizes/small/eval_config.json ... --reward_model runs/tutorial/small/reward_model/reward_model.pt
```

**7. List what the checker would run for this chapter.** `--list` runs nothing:

```bash
.venv/bin/python tutorial/check_tutorial.py --list --chapters 00
```

```
00-start-here.md: 11 bash blocks, 9 run, 2 skipped
  line  197  block  1  run     SIZE=${SIZE:-small}                    # tiny | small | full, or your
  line  212  block  2  skip (creates the clone and the virtual environment (the checker runs inside an existing one))  git clone <repository-url> gemma3-ppo-rlhf
  line  220  block  3  run     uv pip install -r requirements-dev.txt
  line  233  block  4  skip (needs an NVIDIA GPU and driver)  nvidia-smi
  line  243  block  5  run     .venv/bin/python -c "
...
  line  354  block 11  run     .venv/bin/python -c "
```

To check this chapter and the next two the way the tutorial itself is checked (tiny preset, on the CPU), run `.venv/bin/python tutorial/check_tutorial.py --chapters 00 01 02 --size tiny --device cpu`.

## Experiments

**Which logger would a run use right now?** `choose_backend` resolves each of the four values:

```bash
.venv/bin/python -c "
from core.run_logger import BACKENDS, choose_backend
for requested in BACKENDS:
    print(f'{requested:12s} -> {choose_backend(requested)}')
"
```

```
auto         -> local
wandb        -> wandb
local        -> local
tensorboard  -> tensorboard
```

This Mac has `wandb` installed but no W&B login, so `auto` resolves to `local`. After `wandb login` (or with `WANDB_API_KEY` exported) the first line prints `wandb`.

**What would each machine pick?** `select_device_and_dtype` in [`core/runtime.py`](../core/runtime.py), which `Runtime.resolve` calls, is a pure function: it takes the hardware as arguments, so you can ask it about machines you do not have.

```bash
.venv/bin/python -c "
from core.runtime import select_device_and_dtype as pick
print('DGX GB10 (cuda, bf16):', pick('cuda', 'bfloat16', cuda=True, cuda_bf16=True, mps=False))
print('RTX 4090 (cuda, bf16):', pick('cuda', 'bfloat16', cuda=True, cuda_bf16=True, mps=False))
print('older CUDA, no bf16:  ', pick('cuda', 'bfloat16', cuda=True, cuda_bf16=False, mps=False))
print('Mac (mps):            ', pick('cuda', 'bfloat16', cuda=False, cuda_bf16=False, mps=True))
print('CPU only:             ', pick('cuda', 'bfloat16', cuda=False, cuda_bf16=False, mps=False))
"
```

```
DGX GB10 (cuda, bf16): ('cuda', 'bfloat16')
RTX 4090 (cuda, bf16): ('cuda', 'bfloat16')
older CUDA, no bf16:   ('cuda', 'float16')
Mac (mps):             ('mps', 'bfloat16')
CPU only:              ('cpu', 'float32')
```

Both NVIDIA machines of this tutorial support bfloat16 (the RTX 4090 is an Ada GPU, the GB10 a Blackwell one), so they take the same path. Only an older GPU without bfloat16 falls back to float16, which pre-training pairs with a GradScaler (fix 8).

## Exercises

1. Which file does `06_ppo.py` read that `04_sft.py` writes, and which file does it read that `05_reward_model.py` writes? Give the paths for `SIZE=small`.
2. You start pre-training without a W&B account. Where do the loss values go, and what would you change to also get TensorBoard curves?
3. Fix 7 changed `batch_size` from 32 to 8 and `block_size` from 128 to 512. Why did the number of tokens per optimizer update stay the same?
4. You deleted `runs/tutorial/small/sft/` by mistake and want to continue with Chapter 9. Which single command restores what you need, and which stages does it run?

<details><summary>Answer</summary>

1. `runs/tutorial/small/sft/sft_model.pt` (the starting policy and the frozen reference) and `runs/tutorial/small/reward_model/reward_model.pt` (the scorer).
2. With `"logger": "auto"` and no login they go to `runs/tutorial/$SIZE/pretrain/train_log.jsonl`, one JSON object per line. Set `"logger": "tensorboard"` in the preset's `training_config.json` to get the same JSONL file plus TensorBoard event files.
3. Tokens per update = batch size x block size x gradient accumulation steps. 32 x 128 x 32 and 8 x 512 x 32 both equal 131,072.
4. `.venv/bin/python tutorial/code/rebuild.py --size small --upto sft`. It runs `02_pre_training.py` (which only reports that the finished run is finished) and then `04_sft.py`, because the SFT output is missing.

</details>

## Troubleshooting

- **`uv: command not found`.** Install uv with the instructions on its website, open a new shell, and run step 1 again.
- **`ModuleNotFoundError: No module named 'core'`** (or `architecture`). You ran a command from another folder. `cd` to the repository root first; the `tutorial/code/` scripts work from anywhere, the inline `-c` snippets do not.
- **`torch.cuda.is_available()` is `False` on an NVIDIA machine.** The installed torch is a CPU build, or the driver is missing. `nvidia-smi` must list the GPU first; then install a CUDA build as described in step 2.
- **`--device mps requested but torch.backends.mps.is_available() is False`.** You forced a device that this machine lacks. Use `DEVICE=auto`.
- **A W&B login prompt or `wandb` errors.** Set `"logger": "local"` in the config you are running, or `export WANDB_MODE=offline`.
- **The tests take much longer than a minute.** Other GPU work is running; the suite itself runs mostly on the CPU. Close other jobs or wait.

## On your hardware

**Mac (Apple GPU).** The reference machine of this tutorial is an Apple M4 Max with 64 GB of unified memory. PyTorch's `mps` backend runs the model on its GPU with bfloat16 autocast. The `tiny` and `small` presets run the whole chain on it; full pre-training of the 164.7M-parameter `full` preset was measured at about 68.5 hours there (FIXES.md, "Measured on this Mac"), which is why the full run is meant for an NVIDIA GPU. Seeds are fixed everywhere: on the CPU a rerun reproduces every number bit for bit (same versions of Python, torch and the code); on `mps` and `cuda` the order of floating-point additions can differ between runs, so losses agree to a few decimals rather than exactly.

**Linux, NVIDIA DGX GB10.** An Arm (aarch64) Grace CPU and a Blackwell GPU sharing 128 GB of unified memory. Use NVIDIA's PyTorch container or a CUDA build of torch for aarch64 (step 2). The code takes the original CUDA path: `cuda` with bfloat16 autocast and float32 weights. Check it with step 4, which must print `[runtime] device=cuda dtype=bfloat16 (weights float32)`, and with `nvidia-smi` while a run is going.

**Linux, NVIDIA RTX 4090.** An x86-64 machine with a 24 GB Ada GPU that supports bfloat16. The default `torch` wheel includes CUDA. Memory arithmetic for the `full` preset in the default precision: 164,654,976 parameters x 16 bytes (4 for the float32 weight, 4 for its gradient, 8 for AdamW's two moments) = 2.63 GB before activations, well inside 24 GB; activations at batch 8 x 512 add more, and `nvidia-smi` shows the real total of your run. This tutorial does not quote NVIDIA timings it has not measured; Chapter 4 tells you what to time and compare.

On any Linux machine you can copy `data/processed_datasets/*.bin` from another machine instead of re-running `01_data_preparation.py`; Chapter 3 explains the files.

## Recap

- The repository is a from-scratch Gemma 3 270M implementation trained on TinyStories, extended with SFT, a reward model, PPO, GRPO and an evaluation script; nine documented fixes, the architecture untouched.
- The tutorial is one chain: each stage reads the files the previous one wrote under `runs/tutorial/$SIZE/`, and `tutorial/code/rebuild.py` recreates any missing link.
- `SIZE` picks a preset in `config/sizes/` (`tiny` for checks, `small` by default, `full` for a large GPU); `DEVICE` picks `auto`, `cuda`, `mps` or `cpu`.
- Setup is `uv venv --python 3.12` and `uv pip install -r requirements-dev.txt`; on Linux, check `nvidia-smi` and `torch.cuda.is_available()`.
- The tests (293) must pass; one GPU-only test may skip on a CPU-only machine.
- Logging is `auto` (W&B only when logged in), `local`, `wandb` or `tensorboard`.
- `tutorial/check_tutorial.py` runs every chapter's commands, and CI lints and tests every push.

Next: [Chapter 1 — Foundations: attention from first principles](01-foundations.md).
