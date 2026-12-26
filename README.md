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
├── 04_sft.py ... 08_evaluate.py  # Alignment stages (see "Alignment stages" below)
├── architecture/               # Model architecture implementation
│   └── gemma3.py               # Gemma3Model (hidden_states, logits, forward, generate)
├── block/                      # Transformer building blocks
│   ├── attention.py            # Grouped Query Attention
│   ├── feedforward.py          # GeGLU feedforward network (gated GELU)
│   ├── transformer.py          # Transformer block with dual norm
│   ├── rope.py                 # Rotary position embeddings
│   └── rms_norm.py             # RMS normalization
├── core/                       # Shared by pre-training and alignment
│   ├── config.py               # JSON config loading, TrainingConfig
│   ├── runtime.py              # Runtime: device and precision
│   ├── run_logger.py           # RunLogger: W&B or local JSONL
│   ├── io.py                   # atomic_torch_save
│   └── sampling.py             # sample_next: temperature / top-k / greedy
├── config/                     # Configuration files
│   ├── model_config.json       # Model hyperparameters
│   ├── training_config.json    # Pre-training hyperparameters
│   └── {sft,reward,ppo,grpo,eval}_config.json  # Alignment stages
├── data_processor/             # Data processing
│   ├── preparer.py             # TinyStoriesPreparer: download, tokenize, write .bin files
│   └── process.py              # Tokenization functions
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
├── scripts/golden_master.py    # Records every stage's numbers to prove a refactor changed nothing
├── tests/                      # pytest suite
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
- Weights & Biases integration for experiment tracking (optional: without a W&B login, logs go to `data/models/train_log.jsonl`)
- Gradient clipping (max norm 0.5)
- Best model checkpointing based on validation loss
- Mixed precision training with automatic scaling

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

| Script | Config | Reads | Writes | What it does |
|---|---|---|---|---|
| `04_sft.py` | `config/sft_config.json` | `best_model_params.pt` | `sft_model.pt` | Supervised fine-tuning on prompt → story pairs. The loss covers response tokens only. |
| `05_reward_model.py` | `config/reward_config.json` | `sft_model.pt` | `reward_model.pt` | SFT backbone plus a linear score head on the last real token, trained with a Bradley–Terry loss. Each pair sets the record's own story against a damaged version: another record's story, the story cut short, or its sentences shuffled. Prints held-out accuracy for each type. |
| `06_ppo.py` | `config/ppo_config.json` | `sft_model.pt`, `reward_model.pt` | `ppo_policy.pt` | PPO with a value head on detached hidden states, a frozen SFT reference, a per-token KL penalty, GAE and a clipped loss. |
| `07_grpo.py` | `config/grpo_config.json` | `sft_model.pt`, `reward_model.pt` | `grpo_policy.pt` | GRPO: several samples per prompt, with each one's advantage measured against its group. No value head; the KL term is part of the loss. |
| `08_evaluate.py` | `config/eval_config.json` | all of the above | `eval_results.json` | Runs SFT, PPO and GRPO on the same held-out prompts. Reports reward-model score, required-word coverage, end-of-text rate, length and distinct-1/2, then prints samples side by side. |

All checkpoints live in `data/models/`. Each JSON config explains its defaults in a `_notes` key; they are sized for the 270M model on one large GPU. Every script accepts:

- `--config` and `--model_config`
- `--device {auto,cuda,mps,cpu}`; `auto` picks CUDA, then the Apple GPU, then the CPU
- input and output checkpoint paths
- `--limit` (number of examples or prompts) and, except evaluation, `--max_steps`, for quick runs

Weights stay in float32, and GPU forward passes use bf16 autocast. Logging goes to W&B when you are logged in, otherwise to `data/models/<stage>_log.jsonl`.

```bash
python 04_sft.py
python 05_reward_model.py
python 06_ppo.py
python 07_grpo.py
python 08_evaluate.py
# quick smoke run of a single stage, e.g.
python 06_ppo.py --max_steps 3 --limit 50
```

The baseline model has no KV cache, so every RL step regenerates each sequence one token at a time, and sampling takes most of the step. Measured on an Apple M4 Max with the 270M config and random weights:

| Setting | Apple GPU (`mps`) | CPU |
|---|---|---|
| 2 prompts, 64 new tokens | ≈2.5 s | ≈6.2 s |
| 8 prompts, 256 new tokens (the shipped PPO setting) | ≈30 s, about 94% of it sampling | not measured |

On a Mac, use `--device mps` (the `auto` default) at this model size.

Tests: `python -m pytest -q tests`. This includes an end-to-end CPU run of 04–08 on a tiny random model. Lint: `ruff check .` (settings in `ruff.toml`).

## Requirements

- PyTorch 2.0+
- CUDA-capable GPU (recommended)
- Python 3.12+
- Dependencies: datasets, tiktoken, wandb, numpy, tqdm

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