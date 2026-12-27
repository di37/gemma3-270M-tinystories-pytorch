# Gemma3 270M - TinyStories - PyTorch Implementation

This project provides a from-scratch PyTorch implementation of Google DeepMind's Gemma3 270M model. It features a streamlined transformer architecture designed to help users understand and experiment with the core components of large language models.

**Objective:** This project aims to evaluate the coherence and language modeling capabilities of a small transformer-based model (Gemma3 270M) when trained from scratch on the TinyStories dataset. By leveraging TinyStories — a dataset of simple, coherent narratives—we can directly assess how well a compact language model learns to generate logical, contextually consistent, and fluent text. This setup provides valuable insights into the strengths and limitations of small-scale LLMs for story generation.

## Architecture

![architecture](./architecture/architecture.png)

Source: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/12_gemma3

## Overview

This project implements the Gemma3 270M architecture—a 270-million parameter language model—pre-trained entirely from scratch on the TinyStories dataset.

- **270M total parameters**: 170M embedding parameters + 100M transformer parameters
- **Mixed attention patterns**: Combination of sliding window and full attention layers  
- **Efficient architecture**: Optimized for low power consumption and on-device deployment
- **Strong instruction following**: Pre-trained with robust instruction-following capabilities
- **Large-scale training**: Official Gemma3 270M was trained on 6 trillion tokens

**Note**: This implementation uses GPT-2 tokenizer (50K vocabulary) instead of the official Gemma3 270M tokenizer (256K vocabulary) for several practical reasons:

- **🚀 Tokenization Speed**: GPT-2 tokenizer is ~10x faster for large-scale tokenization due to its smaller vocabulary
- **💾 Memory Efficiency**: Reduces embedding layer from ~170M to ~32M parameters, making training feasible on consumer GPUs  
- **⏱️ Training Time**: Faster softmax computation during training and inference due to smaller vocabulary
- **🎯 Dataset Compatibility**: TinyStories is English-only, so GPT-2's 50K vocabulary is sufficient for this use case
- **🔧 Preprocessing Speed**: Large dataset tokenization takes minutes instead of hours

This trade-off prioritizes training efficiency and accessibility while maintaining strong performance on English text tasks.

## Architecture Details

### Model Configuration
- **Vocabulary Size**: 50_257 tokens (GPT-2 tokenizer)
- **Context Length**: 32_768 tokens
- **Embedding Dimension**: 640
- **Number of Layers**: 18
- **Attention Heads**: 4
- **Hidden Dimension**: 2048
- **Head Dimension**: 256

### Key Features
1. **Grouped Query Attention (GQA) - technically Multi Query Attention**: Efficient attention mechanism with configurable key-value groups
2. **RoPE (Rotary Position Embeddings)**: Dual RoPE bases for local (10_000) and global (1_000_000) context
3. **Sliding Window Attention**: 512-token sliding window for efficient local context processing
4. **Mixed Layer Types**: Strategic placement of full attention layers (layers 6, 12, 18) among sliding attention layers
5. **RMS Normalization**: Root Mean Square normalization with Gemma3-style (1 + weight) scaling
6. **GELU Activation**: GELU activation function in feedforward blocks

## Project Structure

```
gemma3-270m/
├── 01_data_preparation.py      # Data preparation (TinyStoriesPreparer)
├── 02_pre_training.py          # Pre-training (PreTrainer), W&B or local logging, resume
├── 03_inference.ipynb          # Inference and generation notebook
├── sample.py                   # Stories from any checkpoint (temperature, top-k, top-p)
├── evaluate_checkpoint.py      # Validation loss and perplexity of a checkpoint
├── visualize_attention.py      # Attention heatmaps (PNG or TensorBoard)
├── 04_sft.py ... 08_evaluate.py  # Alignment stages (see "Alignment stages" below)
├── architecture/               # Model architecture implementation
│   └── gemma3.py               # Gemma3Model (hidden_states, logits, forward, generate)
├── block/                      # Transformer building blocks
│   ├── attention.py            # Grouped Query Attention
│   ├── feedforward.py          # GeGLU feedforward network (gated GELU)
│   ├── transformer.py          # Transformer block with dual norm
│   ├── kv_cache.py             # KVCache, RollingKVCache (sliding layers), attention sinks
│   ├── rope.py                 # Rotary position embeddings
│   └── rms_norm.py             # RMS normalization
├── core/                       # Shared by pre-training and alignment
│   ├── config.py               # JSON config loading, TrainingConfig
│   ├── runtime.py              # Runtime: device and precision
│   ├── run_logger.py           # RunLogger: local JSONL, plus W&B or TensorBoard
│   ├── io.py                   # atomic_torch_save
│   ├── precision.py            # "precision": autocast, bf16_master or bf16_pure
│   ├── master_weights.py       # MasterWeightOptimizer: fp32 master copy of bf16 weights
│   └── sampling.py             # sample_next: temperature / top-k / top-p / greedy
├── config/                     # Configuration files
│   ├── model_config.json       # Model hyperparameters
│   ├── training_config.json    # Pre-training hyperparameters
│   └── {sft,reward,ppo,grpo,eval}_config.json  # Alignment stages
├── data_processor/             # Data processing
│   ├── preparer.py             # TinyStoriesPreparer: download, tokenize, write .bin files
│   ├── process.py              # Tokenization functions
│   ├── byte_tokenizer.py       # ByteTokenizer
│   ├── bpe.py                  # BPETrainer, BPETokenizer
│   └── tokenizer_compare.py    # Bytes vs BPE vs GPT-2, characters per token
├── training/                   # Pre-training
│   ├── pre_trainer.py          # PreTrainer: the training loop
│   ├── batching.py             # MemmapBatcher: get_batch
│   ├── loss.py                 # LossEstimator: estimate_loss
│   ├── checkpoint.py           # TrainingCheckpoint, TrainingState (resume)
│   └── lr_schedule.py          # build_lr_scheduler: warmup + cosine
├── alignment/                  # SFT, reward model, PPO, GRPO, evaluation
│   ├── cli.py                  # Command-line arguments of scripts 04-08
│   ├── data/                   # Instruct records, prompt template, SFT examples, preference pairs
│   ├── models/                 # RewardModel, PolicyWithValue, checkpoint files
│   ├── rl/                     # Sampling, rollouts, PPO and GRPO maths
│   ├── trainers/               # BaseTrainer, SFTTrainer, RewardModelTrainer, PPOTrainer, GRPOTrainer
│   └── evaluation/             # Evaluator, metrics
├── moe/                        # Mixture of experts: router, MoE layer and block, MoEGemma3Model
├── analysis/                   # Checkpoint loading, generation, perplexity, attention maps
├── config/sizes/{tiny,small,full}/  # Size presets of every config, used by the tutorial
├── scripts/golden_master.py    # Records every stage's numbers to prove a refactor changed nothing
├── tests/                      # pytest suite
├── tutorial/                   # The step-by-step tutorial (NN-*.md chapters)
│   ├── code/                   # Every script the chapters run, by topic, plus rebuild.py
│   ├── check_tutorial.py       # Runs the chapters' commands and stops at the first failure
│   └── check_quotes.py         # Fails when a code block in a chapter no longer matches the code
├── book/                       # Builds the tutorial into one Typst PDF (book/README.md)
├── docs/cs336-coverage.md      # Stanford CS336 lectures and where this repo covers them
├── .github/workflows/ci.yml    # Tests and lint on every push
└── data/                       # Data storage
    ├── models/                 # Saved model checkpoints
    └── processed_datasets/     # Processed training data
```

[ARCHITECTURE.md](ARCHITECTURE.md) maps every package to its responsibilities and main classes.

## Training Details

### Dataset
- **TinyStories**: A dataset of simple stories for training small language models
- Tokenized using GPT-2 tokenizer instead of Gemma3's native tokenizer because:
  - GPT-2 tokenizer is ~10x faster for large-scale tokenization
  - TinyStories is English-only, so GPT-2's 50K vocabulary is sufficient  
  - Reduces model size and training time compared to Gemma3's 256K vocabulary
  - Official Gemma3 270M was trained on 6 trillion tokens from diverse multilingual sources
- Processed into memory-mapped binary files for efficient loading

### Training Configuration
- **Learning Rate**: 1e-4 with cosine annealing
- **Warmup Steps**: 1,000
- **Max Iterations**: 150,000
- **Batch Size**: 8 (was 32; same tokens per update)
- **Block Size**: 512 tokens (was 128; whole stories fit, see FIXES.md)
- **Gradient Accumulation**: 32 steps
- **Mixed Precision**: bfloat16
- **Optimizer**: AdamW with β₁=0.9, β₂=0.95, weight decay=0.1

### Training Features
- Logging to `data/models/train_log.jsonl`, plus Weights & Biases when you are logged in, or TensorBoard (`"logger": "tensorboard"`)
- Gradient clipping (max norm 0.5)
- Best model checkpointing based on validation loss; exact resume after an interruption
- Mixed precision (`"precision"`): `autocast` (default: fp32 weights, bf16 autocast), `bf16_master` (bf16 weights with an fp32 master copy and fp32 optimizer states, the recipe taught in Stanford CS336, Micikevicius et al. 2017) or `bf16_pure` (a demonstration that loses updates)

## Usage

### Data Preparation
```python
python 01_data_preparation.py
```
This downloads the TinyStories dataset and preprocesses it into binary format.

### Training
```python
python 02_pre_training.py
```
Trains the model with W&B logging when you are logged in to W&B, otherwise logs to `data/models/train_log.jsonl`. Rerunning the script resumes from `data/models/training_state.pt`. See [FIXES.md](FIXES.md) for all changes to the original training code.

### Inference
Open `03_inference.ipynb` in Jupyter to:
- Load trained model checkpoints
- Generate text completions
- Test instruction following

## Alignment stages

After pre-training, scripts 04–08 turn the story model into one that follows instructions, then align it with a reward model. Their code is in `alignment/` (one trainer class per stage, see [ARCHITECTURE.md](ARCHITECTURE.md)), built around the baseline model. The task comes from [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct). Its two text files are downloaded to `data/instruct/` on first use (train 2.7 GB, valid 27 MB). Every prompt uses one short template:

```
Write a story.
Words: <required words>
Features: <e.g. Dialogue, BadEnding>
Summary: <one sentence>
Story:
```

Only the fields a record has are listed. The response is the story followed by `<|endoftext|>` (id 50256, also used for padding).

Each script reads the checkpoint an earlier one wrote; all live in `data/models/`. The settings are in `config/`: `sft_config.json`, `reward_config.json`, `ppo_config.json`, `grpo_config.json` and `eval_config.json`, in script order.

| Script | Reads | Writes |
|---|---|---|
| `04_sft.py` | `best_model_params.pt` | `sft_model.pt` |
| `05_reward_model.py` | `sft_model.pt` | `reward_model.pt` |
| `06_ppo.py` | `sft_model.pt`, `reward_model.pt` | `ppo_policy.pt` |
| `07_grpo.py` | `sft_model.pt`, `reward_model.pt` | `grpo_policy.pt` |
| `08_evaluate.py` | all of the above | `eval_results.json` |

What each stage does:

- **`04_sft.py`, supervised fine-tuning.** Trains on prompt → story pairs; the loss covers the response tokens only.
- **`05_reward_model.py`, reward model.** The SFT backbone plus a linear score head on the last real token, trained with a Bradley–Terry (or margin) loss. Each pair sets a record's own story against a damaged version: another record's story, the story cut short, or its sentences shuffled. Prints held-out accuracy for each type.
- **`06_ppo.py`, PPO.** A value head on detached hidden states, a frozen SFT reference, a per-token KL penalty, GAE and a clipped loss.
- **`07_grpo.py`, GRPO.** Several samples per prompt, each one's advantage measured against its group. No value head; the KL term is part of the loss.
- **`08_evaluate.py`, evaluation.** Runs SFT, PPO and GRPO on the same held-out prompts. Reports reward-model score, required-word coverage, end-of-text rate, length and distinct-1/2, then prints samples side by side.

Each JSON config explains its defaults in a `_notes` key; they are sized for the 270M model on one large GPU. Every script accepts:

- `--config` and `--model_config`
- `--device {auto,cuda,mps,cpu}`; `auto` picks CUDA, then the Apple GPU, then the CPU
- input and output checkpoint paths
- `--limit` (number of examples or prompts) and, except evaluation, `--max_steps`, for quick runs

By default weights stay in float32 and GPU forward passes use bf16 autocast (`"precision"` in each config also offers `bf16_master` and `bf16_pure`). Every stage logs to `data/models/<stage>_log.jsonl`, and also to W&B when you are logged in.

```bash
python 04_sft.py
python 05_reward_model.py
python 06_ppo.py
python 07_grpo.py
python 08_evaluate.py
# quick smoke run of a single stage, e.g.
python 06_ppo.py --max_steps 3 --limit 50
```

By default (`"use_kv_cache": false`, as in the original code) every RL step regenerates each sequence one token at a time without a cache, and sampling takes most of the step. Measured on an Apple M4 Max with the 270M config and random weights, without the cache:

| Setting | Apple GPU (`mps`) | CPU |
|---|---|---|
| 2 prompts, 64 new tokens | ≈2.5 s | ≈6.2 s |
| 8 prompts, 256 new tokens (the shipped PPO setting) | ≈30 s, about 94% of it sampling | not measured |

On a Mac, use `--device mps` (the `auto` default) at this model size. Set `"use_kv_cache": true` in `ppo_config.json`, `grpo_config.json` or `eval_config.json` to sample with the KV cache (`block/kv_cache.py`): on the tutorial's `small` model a PPO rollout batch was 2.5× faster on the Apple GPU and 10.7× faster on the CPU (tutorial Chapter 6).

Tests: `python -m pytest -q tests`. This includes an end-to-end CPU run of 04–08 on a tiny random model. Lint: `ruff check .` (settings in `ruff.toml`).

## Stanford CS336 coverage

[docs/cs336-coverage.md](docs/cs336-coverage.md) maps each lecture and assignment of Stanford CS336, *Language Modeling from Scratch* (Spring 2026), to where this repository covers it (or not yet).

## Tutorial

`tutorial/` is a step-by-step course through this repository in 13 chapters (00–12): foundations of attention, the Gemma 3 architecture, tokenizers and data, pre-training (with three mixed-precision modes), generation, the KV cache, mixture of experts, SFT, the reward model, PPO, GRPO and evaluation. Every command in it runs as written from a fresh clone; you do not need anything outside the
repository.

**Start.**

```bash
git clone <this repository> gemma3-ppo-rlhf && cd gemma3-ppo-rlhf
uv venv --python 3.12
uv pip install -r requirements-dev.txt
```

Then open [`tutorial/00-start-here.md`](tutorial/00-start-here.md) and follow the chapters in order.
Run every command from the repository root; the tutorial calls `.venv/bin/python` directly, so no
activation is needed.

**One chain, three sizes.** The chapters form one chain: you pre-train your own model, then fine-tune it,
train a reward model on it, align it with PPO and GRPO and evaluate it. Each stage reads the files the
previous stage wrote under `runs/tutorial/<size>/` (git-ignored; `data/models/` is never touched):

```
pretrain/best_model_params.pt -> sft/sft_model.pt -> reward_model/reward_model.pt
                              -> ppo/ppo_policy.pt, grpo/grpo_policy.pt -> eval/eval_results.json
```

The model and every stage's settings come from a size preset in `config/sizes/` (see
[`config/README.md`](config/README.md)): `tiny` (a 2-layer model; the whole chain in a few minutes, even
on a CPU), `small` (the default: a 6-layer, 256-wide Gemma 3; pre-training takes about 30 minutes on an
Apple M4 Max GPU) and `full` (the real 270M model with the shipped settings). Chapters set
`SIZE=${SIZE:-small}`; export `SIZE=tiny` before you start to go through everything quickly.

The pre-training script takes the preset's files as flags (without flags it behaves exactly as before):

```bash
.venv/bin/python 02_pre_training.py --training_config config/sizes/small/training_config.json \
    --model_config config/sizes/small/model_config.json --out_dir runs/tutorial/small/pretrain
```

Flags: `--training_config`, `--model_config`, `--out_dir` (where `best_model_params.pt`,
`training_state.pt` and `train_log.jsonl` go), `--data_dir` (where the `.bin` files are read) and
`--device {auto,cuda,mps,cpu}`. Scripts 04–08 already take `--config`, `--model_config` and their
checkpoint paths.

**Skipped a chapter?** `tutorial/code/rebuild.py` replays the earlier stages with the same commands the
chapters show, and skips any stage that has finished (a stopped pre-training run is resumed; a stopped PPO or GRPO run is run again):

```bash
.venv/bin/python tutorial/code/rebuild.py --size small --upto sft      # pre-training, then SFT
.venv/bin/python tutorial/code/rebuild.py --size tiny --print          # just print every command
```

**Checking the tutorial.** `tutorial/check_tutorial.py` extracts the fenced `bash` blocks of every
chapter and runs them in order, one bash session per chapter (`set -euo pipefail`, a time limit per
block, logs under `runs/tutorial/check/`), and stops at the first failure with the block and its output.
A block preceded by `<!-- skip-check: <reason> -->` on the line above its fence is not run (for commands
that need a large GPU or run for hours). `--size` (default `tiny`, or any preset folder in `config/sizes/`) is exported as `SIZE`.

```bash
.venv/bin/python tutorial/check_tutorial.py --list                 # blocks and skip markers, runs nothing
.venv/bin/python tutorial/check_tutorial.py --chapters 05 07        # some chapters (file-name prefixes)
.venv/bin/python tutorial/check_tutorial.py --fresh                 # in a fresh copy with a fresh .venv
.venv/bin/python tutorial/check_tutorial.py --repeat --device cpu   # the chain twice: same numbers?
.venv/bin/python tutorial/check_tutorial.py --fresh --download    # as on a new machine: downloads the data too
```

`--fresh` copies the tracked and untracked-but-not-ignored files to a temporary folder, creates a new
`.venv` there with uv, and links `data/processed_datasets/*.bin` and `data/instruct/` from this copy when
present (a reader downloads them in the data chapter instead); `--download` skips the links and downloads everything, with an empty Hugging Face cache.

**Checking the quoted code.** The chapters explain the code by quoting it in fenced `python` blocks.
`tutorial/check_quotes.py` fails when a block no longer matches the file it was taken from, so a change
to the code cannot leave a stale quote in a chapter. It compares code only: comments, spacing, line
wrapping and the type hints of a `def` line may differ, and a quote may leave lines out. It also runs
as a test (`tests/test_check_quotes.py`), so CI checks every push. A block that is a sketch and not a
quote takes the same `<!-- skip-check: <reason> -->` marker.

```bash
.venv/bin/python tutorial/check_quotes.py
```

## Requirements

- Python 3.12+, PyTorch 2.0+
- `requirements.txt`: every script's runtime dependencies (torch, tiktoken, numpy, tqdm, datasets, transformers, tokenizers, wandb, tensorboard, matplotlib); `requirements-dev.txt` adds pytest and ruff (what CI installs)
- Tested on macOS with an Apple GPU (`mps`) and on the CPU; the tutorial also gives commands for Linux with NVIDIA GPUs (DGX GB10, RTX 4090)

## Performance

The model achieves:
- Efficient training on consumer GPUs
- Strong performance for its size class
- Low power consumption suitable for edge deployment
- Good instruction-following capabilities after fine-tuning

### Training Results

Detailed training analysis and model evaluation can be found in [`results/README.md`](results/README.md), which includes:

- **📊 Loss Analysis**: Training and validation loss curves showing smooth convergence without overfitting
- **📝 Qualitative Evaluation**: Story generation examples demonstrating coherent narrative abilities
- **📈 Training Dynamics**: Gradient norm analysis and learning rate schedule evaluation
- **🎯 Model Performance**: Final perplexity metrics and generation quality assessment

**Key Results:**
- Final train loss: 1.8 (perplexity ~6.0)
- Final validation loss: 2.0 (perplexity ~7.4) 
- Excellent generalization with no overfitting observed
- Coherent story generation with proper grammar and age-appropriate content

## References

This implementation is inspired by:
- [I pre-trained Gemma3 270M from scratch - tutorial from Vizuara](https://youtu.be/bLDlwcl6hbA)
- [Google DeepMind's Gemma3 270M model](https://huggingface.co/google/gemma-3-270m)
- [Official Gemma3 270M Blog Post](https://developers.googleblog.com/en/introducing-gemma-3-270m/)

**Official Gemma3 270M Specifications:**
- 256K vocabulary tokenizer
- 32K context length (matches this implementation)
- 270M parameters (170M embedding + 100M transformer)
- Trained on 6 trillion tokens
- Multimodal capabilities (text + images)
- Support for 140+ languages