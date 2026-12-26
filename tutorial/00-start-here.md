# Chapter 0 — Start here

> By the end of this chapter you know what this repository builds, how its eight scripts hand checkpoints to each other, and you have a working environment that passes all 90 tests.

**Time:** ~20 min reading, ~10 min running.  **Prerequisite:** none beyond Python and PyTorch (`nn.Module`, autograd, optimizers, a training loop).

## Why this matters

This repository is your own from-scratch PyTorch implementation of Google DeepMind's Gemma 3 270M architecture, trained from random weights on TinyStories, a dataset of about two million short stories written in simple English. Scripts `01`–`03` are your original baseline: prepare the data, pre-train, and generate stories in a notebook. Scripts `04`–`08` extend it with the stages that turn a story generator into a model that follows instructions and is tuned by a reward signal: supervised fine-tuning (SFT), a reward model, PPO, GRPO and an evaluation that compares them.

The tutorial walks through all of it on this one codebase, so every idea you read about is a few lines of code you can open, run and change. A small number of bugs in the baseline were fixed on purpose; everything else is exactly as you wrote it. [FIXES.md](../FIXES.md) lists each change, and this chapter summarises them.

## The idea

Modern chat models are built in three stages. Each stage starts from the weights the previous one saved.

1. **Pre-training.** The model reads a large amount of text and learns to predict the next token. Here: 474 million tokens of TinyStories. The result writes stories but cannot follow instructions.
2. **Supervised fine-tuning (SFT).** The model trains on prompt and response pairs, with the loss on the response only. Here: TinyStories-Instruct prompts ("Write a story. Words: ... Summary: ...") followed by a story.
3. **RLHF (reinforcement learning from human feedback).** A reward model learns to score responses; the policy then trains to raise that score while a KL penalty keeps it close to the SFT model. Here: PPO and GRPO, with a reward model trained on automatically built preference pairs.

This is how the checkpoints flow between the scripts. Everything is written under `data/`.

```
  Hugging Face: roneneldan/TinyStories
        |
        |  01_data_preparation.py
        v
  data/processed_datasets/train.bin, validation.bin      (uint16 token ids)
        |
        |  02_pre_training.py          (also writes training_state.pt, train_log.jsonl)
        v
  data/models/best_model_params.pt  ------------------>  03_inference.ipynb
        |
        |  04_sft.py   <-- data/instruct/TinyStories-Instruct-{train,valid}.txt
        v                  (downloaded on first use)
  data/models/sft_model.pt
        |
        +---------------------------+------------------------+
        |                           |                        |
        |  05_reward_model.py       |                        |
        v                           |                        |
  data/models/reward_model.pt ------+-----------+            |
        |                           |           |            |
        |                           v           v            v
        |                      06_ppo.py                07_grpo.py
        |                           |                        |
        |                           v                        v
        |              data/models/ppo_policy.pt   data/models/grpo_policy.pt
        |                           |                        |
        +-------------------------> 08_evaluate.py <---------+   (also reads sft_model.pt)
                                    |
                                    v
                          data/models/eval_results.json
```

The roadmap:

| Chapter | File | What you build or learn |
|---|---|---|
| 0 | [00-start-here.md](00-start-here.md) | The pipeline, the fixes, a working environment |
| 1 | [01-architecture.md](01-architecture.md) | Every layer of `Gemma3Model`: RMSNorm, RoPE, multi-query attention, sliding windows, GeGLU, `hidden_states` / `logits` / `generate` |
| 2 | [02-data.md](02-data.md) | Tokenising TinyStories with GPT-2 BPE into `uint16` memmaps (`TinyStoriesPreparer`), and sampling batches (`MemmapBatcher`) |
| 3 | [03-pre-training.md](03-pre-training.md) | The pre-training loop: mixed precision, gradient accumulation, LR schedule, resume |
| 4 | [04-inference.md](04-inference.md) | Sampling stories from the trained model: temperature, top-k, end-of-text |
| 5 | [05-sft.md](05-sft.md) | Supervised fine-tuning on instruction prompts, with a response-only loss |
| 6 | [06-reward-model.md](06-reward-model.md) | A reward model trained with a Bradley–Terry loss on preference pairs |
| 7 | [07-ppo.md](07-ppo.md) | RLHF with PPO: rollouts, value head, KL penalty, GAE, clipped loss |
| 8 | [08-grpo.md](08-grpo.md) | RLHF with GRPO: group-relative advantages, no value head |
| 9 | [09-evaluation.md](09-evaluation.md) | Comparing SFT, PPO and GRPO, spotting reward hacking, and running everything on the DGX |

### Glossary

- **Token:** an integer id for a piece of text; the GPT-2 tokenizer used here has 50,257 of them.
- **BPE (byte-pair encoding):** the algorithm that splits text into tokens by merging frequent byte pairs.
- **Logits:** the raw scores the model outputs for every token in the vocabulary, before softmax.
- **Context window (`block_size`):** the number of tokens the model sees at once during training; 512 here.
- **Micro-batch:** one forward and backward pass; gradients from several micro-batches are summed before one optimizer update (gradient accumulation).
- **Master weights:** the float32 copy of the parameters that the optimizer updates, even when the matrix multiplications run in bfloat16.
- **Autocast:** a PyTorch context that runs chosen operations in a lower precision such as bfloat16, without changing how weights are stored.
- **Memmap:** a NumPy array backed by a file on disk, read in pieces as needed.
- **Policy:** in RLHF, the language model being trained.
- **Reward model:** a network that reads a prompt and response and outputs one number, higher meaning better.
- **KL penalty:** a cost for drifting away from a reference model's token probabilities.
- **PPO / GRPO:** two reinforcement learning algorithms that update the policy from sampled responses and their rewards.

## Code tour

The repository, top to bottom:

```
01_data_preparation.py   TinyStoriesPreparer: download, tokenise, write .bin files            (Chapter 2)
02_pre_training.py       PreTrainer: pre-train Gemma3Model, save best_model_params.pt         (Chapter 3)
03_inference.ipynb       load the checkpoint and generate stories                             (Chapter 4)
04_sft.py ... 08_evaluate.py   one trainer class per stage, then the Evaluator                (Chapters 5-9)
core/                    shared: config loading, Runtime (device, precision), RunLogger,
                         atomic checkpoint save, sample_next
architecture/            Gemma3Model (hidden_states, logits, forward, generate)               (Chapter 1)
block/                   attention, feed-forward, RMSNorm, RoPE, transformer block            (Chapter 1)
data_processor/          TinyStoriesPreparer and the tokenizer functions                      (Chapter 2)
training/                PreTrainer, MemmapBatcher, LossEstimator, LR schedule, resume        (Chapters 2-3)
alignment/               cli, data/, models/, rl/, trainers/, evaluation/                     (Chapters 5-9)
config/                  one JSON file per stage
scripts/                 golden_master.py: records every stage's numbers to check a refactor
tests/                   90 tests, including an end-to-end CPU run of 04-08
```

The numbered scripts are thin entry points: each parses its arguments and calls one class. [ARCHITECTURE.md](../ARCHITECTURE.md) maps every package to its main classes and explains how the code was reorganised from your original layout without changing any result.

### What was fixed in your baseline

Fixes 1–7 each have a test in `tests/test_fixes.py` or `tests/test_resume.py`. The details and reasoning are in [FIXES.md](../FIXES.md).

| # | Fix | One line |
|---|---|---|
| 1 | Master weights in float32 | Weights were stored in bfloat16, so most AdamW updates rounded away; now float32 weights with bfloat16 autocast. |
| 2 | Learning-rate schedule | `min_lr` (5e-4) was above the peak (1e-4) and the scheduler stepped per micro-batch; now `min_lr` 1e-5, stepped per optimizer update. |
| 3 | End-of-text between stories | Stories were concatenated with no separator; now one `<\|endoftext\|>` (id 50256) follows every story. |
| 4 | Apple-silicon GPU | The device was `cuda` or `cpu`; now `cuda`, then `mps`, then `cpu`. The CUDA path is unchanged. |
| 5 | Weights & Biases optional | `wandb.login()` blocked without an account; now W&B is used only when you are logged in, otherwise a local JSONL log. |
| 6 | Resume | Only the best weights were saved; now the full training state (including the random-number state) is saved after each evaluation, a rerun continues exactly, and a finished run is marked as finished. |
| 7 | Context length 512 | `block_size` 128 rarely held a whole story; now 512 with batch 8, the same 131,072 tokens per update. |
| 8 | Gradient clipping on float16 | Gradients were clipped before un-scaling (wrong on the float16 path) and the deprecated `torch.cuda.amp.GradScaler` was used; both fixed, no change with bfloat16. |
| 9 | Inference notebook | Wrong checkpoint path and no device placement; both corrected. |

Two things were left alone on purpose: the evaluation schedule (`eval_iters` 500 is both the interval and the number of batches, which makes evaluation expensive) and `requirements.txt` not listing `datasets`, `transformers` and `wandb` (you install them by hand below).

### Logging: Weights & Biases is optional

[`core/run_logger.py`](../core/run_logger.py) (`RunLogger`, `choose_backend`) decides where metrics go. With `"logger": "auto"` (the default in every config file) it uses W&B only if the `wandb` package is installed and you are logged in, through `WANDB_API_KEY` or `~/.netrc`. Otherwise it writes one JSON object per line to `data/models/train_log.jsonl` for pre-training, or `data/models/<stage>_log.jsonl` for stages 04–07. Set `"logger": "wandb"` or `"local"` in a config to force one.

### Where outputs go

Everything the scripts produce lives under `data/` and is ignored by git (see [`.gitignore`](../.gitignore)):

| Path | Written by |
|---|---|
| `data/processed_datasets/train.bin`, `validation.bin` | `01_data_preparation.py` |
| `data/models/best_model_params.pt`, `training_state.pt`, `train_log.jsonl` | `02_pre_training.py` |
| `data/instruct/TinyStories-Instruct-train.txt` (2.7 GB), `-valid.txt` (27 MB) | downloaded on first use by `04`–`08` |
| `data/models/sft_model.pt`, `reward_model.pt`, `ppo_policy.pt`, `grpo_policy.pt` | `04`, `05`, `06`, `07` |
| `data/models/eval_results.json` | `08_evaluate.py` |

## Run it

All commands run from the repository root, because the code opens `config/*.json` and `data/...` with relative paths.

**1. Create the virtual environment.** [uv](https://docs.astral.sh/uv/) creates it in `.venv`:

```bash
cd ~/Desktop/gemma3-ppo-rlhf
uv venv --python 3.12
```

```
Using CPython 3.12.10 interpreter at: ...
Creating virtual environment at: .venv
Activate with: source .venv/bin/activate
```

**2. Install the dependencies.** `requirements.txt` lists torch, tiktoken, numpy, tqdm and huggingface_hub; the code also imports `datasets`, `transformers` and `wandb`, and the tests need `pytest`. uv finds `.venv` in the current folder, so no activation is needed:

```bash
uv pip install -r requirements.txt datasets transformers wandb pytest
```

On this Mac the packages were already installed, so uv only checked them:

```
Checked 9 packages in 26ms
```

The tutorial calls `.venv/bin/python` directly, so every command works whether or not you ran `source .venv/bin/activate`.

**3. Check that PyTorch sees the GPU.**

```bash
.venv/bin/python -c "
import torch
print('torch', torch.__version__)
print('cuda:', torch.cuda.is_available(), '| mps:', torch.backends.mps.is_available())
"
```

```
torch 2.16.0
cuda: False | mps: True
```

`mps` is PyTorch's backend for Apple-silicon GPUs. Now ask the code which device and precision pre-training will use. These are the same calls `02_pre_training.py` makes: `TrainingConfig.from_json()` reads `config/training_config.json`, and `Runtime.resolve` in [`core/runtime.py`](../core/runtime.py) picks the device:

```bash
.venv/bin/python -c "
from core.config import TrainingConfig
from core.runtime import Runtime
config = TrainingConfig.from_json()
runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype)
print(runtime)
print(runtime.describe(), '| logger:', config.logger)
"
```

```
Runtime(device='mps', dtype='bfloat16', param_dtype=torch.float32)
[runtime] device=mps dtype=bfloat16 (weights float32) | logger: auto
```

Read it as: run on the Apple GPU, autocast matrix multiplications to bfloat16, keep the weights in float32, and pick the logger automatically.

**4. Run the tests.**

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

```
........................................................................ [ 80%]
..................                                                       [100%]
90 passed in 36.29s
```

`-p no:cacheprovider` stops pytest from writing a `.pytest_cache` folder into the repo. The suite includes the tests for every fix and an end-to-end CPU run of scripts 04–08 on a tiny random model.

## Experiments

**Which logger would a run use right now?**

```bash
.venv/bin/python -c "from core.run_logger import choose_backend; print(choose_backend('auto'))"
```

```
local
```

This Mac has `wandb` installed but no W&B login, so runs log to JSONL files. If you run `wandb login` (or export `WANDB_API_KEY`), the same command prints `wandb`.

**What device would each machine pick?** `select_device_and_dtype` in [`core/runtime.py`](../core/runtime.py), which `Runtime.resolve` calls, is a pure function, so you can ask it about hardware you do not have:

```bash
.venv/bin/python -c "
from core.runtime import select_device_and_dtype as pick
print('DGX (cuda, bf16):', pick('cuda', 'bfloat16', cuda=True, cuda_bf16=True, mps=False))
print('Mac (mps):       ', pick('cuda', 'bfloat16', cuda=False, cuda_bf16=False, mps=True))
print('CPU only:        ', pick('cuda', 'bfloat16', cuda=False, cuda_bf16=False, mps=False))
"
```

```
DGX (cuda, bf16): ('cuda', 'bfloat16')
Mac (mps):        ('mps', 'bfloat16')
CPU only:         ('cpu', 'float32')
```

## Exercises

1. Which file does `06_ppo.py` read that `04_sft.py` writes, and which file does it read that `05_reward_model.py` writes?
2. You start pre-training without a W&B account. Where do the loss values go, and what single config change would send them to W&B once you have logged in?
3. Fix 7 changed `batch_size` from 32 to 8 and `block_size` from 128 to 512. Why did the number of tokens per optimizer update stay the same?

<details><summary>Answer</summary>

1. It reads `data/models/sft_model.pt` (the starting policy and the frozen reference) and `data/models/reward_model.pt` (the scorer).
2. To `data/models/train_log.jsonl`, one JSON object per line. With `"logger": "auto"` nothing needs to change once you are logged in; to make the choice explicit, set `"logger": "wandb"` in `config/training_config.json`.
3. Tokens per update = batch size x block size x gradient accumulation steps. 32 x 128 x 32 and 8 x 512 x 32 both equal 131,072.

</details>

## On this Mac / on the DGX

**This Mac** is an Apple M4 Max with 64 GB of unified memory. PyTorch's `mps` backend runs the model on its GPU with bfloat16 autocast. It is fast enough for everything in Chapters 1–2 and for short smoke runs of every stage, but full pre-training of the 164.7M-parameter model (the "270M" name counts Gemma's own 262k-token vocabulary; Chapter 1 explains) measured about 68.5 hours here, so the long runs are meant for the DGX.

**The DGX GB10** is an NVIDIA Grace Blackwell machine: an Arm (aarch64) CPU and a Blackwell GPU sharing unified memory, running Linux with CUDA. Two things differ from the Mac:

- You need a PyTorch build compiled for CUDA on aarch64. The simplest route is NVIDIA's PyTorch container from the NGC catalogue (`nvcr.io/nvidia/pytorch`), which ships such a build; pick the tag NVIDIA's documentation recommends for your DGX software release. Inside it, install the remaining packages with `pip install -r requirements.txt datasets transformers wandb pytest`; pip sees that the container's torch already satisfies `torch>=2.0.0` and leaves it alone. If you prefer a virtual environment inside the container, create it with `python -m venv --system-site-packages .venv` so it can see the container's torch.
- The code takes the original CUDA path there: `cuda` with bfloat16 autocast and float32 master weights, as the experiment above shows. Run the same checks: `torch.cuda.is_available()` should be `True`, the `Runtime.resolve` check should print `[runtime] device=cuda dtype=bfloat16 (weights float32)`, and the 90 tests should pass.

You can copy `data/processed_datasets/*.bin` from the Mac instead of re-running `01_data_preparation.py`; Chapter 2 explains the files. Your numbers on the DGX will be your own; this tutorial does not quote DGX timings it has not measured.

## Recap

- The repo is your Gemma 3 270M implementation trained from scratch on TinyStories, extended with SFT, a reward model, PPO, GRPO and an evaluation script.
- The pipeline is pre-training, then SFT, then RLHF; each stage loads the checkpoint the previous one wrote to `data/models/`.
- Nine bug fixes are documented in FIXES.md (1–7 with tests); the architecture and tokenizer are untouched, and the later reorganisation into classes changed no result.
- W&B is optional: without a login, metrics go to JSONL files in `data/models/`.
- On this Mac, the code runs on the `mps` GPU with bfloat16 autocast; on the DGX it takes the CUDA path.
- Run every command from the repo root with `.venv/bin/python`; the 90 tests should pass.

Next: [Chapter 1 — The Gemma 3 architecture](01-architecture.md).
