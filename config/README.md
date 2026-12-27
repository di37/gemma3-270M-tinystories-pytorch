# Config Module

This module contains JSON configuration files that define model architecture and training hyperparameters.

## Configuration Files

### `model_config.json`
Defines the Gemma3 270M model architecture parameters.

**Core Parameters:**
- `vocab_size`: 50,257 - Size of the token vocabulary (GPT-2 tokenizer)
  - Note: Official Gemma3 270M uses 256,000 vocab size with its native tokenizer
- `context_length`: 32,768 - Maximum sequence length the model can process
- `emb_dim`: 640 - Dimension of token embeddings and model hidden states
- `n_heads`: 4 - Number of attention heads
- `n_layers`: 18 - Number of transformer blocks
- `hidden_dim`: 2,048 - Dimension of feedforward network intermediate layer
- `head_dim`: 256 - Dimension per attention head

**Attention Configuration:**
- `qk_norm`: true - Enables RMS normalization for queries and keys
- `n_kv_groups`: 1 - Number of key-value groups (1 = Multi-Query Attention)
- `query_pre_attn_scalar`: 256 - Scaling factor applied to queries before attention

**Position Encoding:**
- `rope_local_base`: 10,000 - RoPE theta base for sliding window attention
- `rope_base`: 1,000,000 - RoPE theta base for full attention layers
- `sliding_window`: 512 - Size of the sliding attention window

**Layer Types:**
- Array of 18 attention types: mix of "sliding_attention" and "full_attention"
- Full attention at layers 6, 12, and 18 for capturing long-range dependencies
- Sliding attention for all other layers for efficiency

**Data Type:**
- `dtype`: "bfloat16" - Precision for computations (autocast). Weights are stored in float32 (`ptdtype` in training_config.json); see FIXES.md

### `training_config.json`
Defines training hyperparameters and optimization settings.

**Learning Rate Schedule:**
- `learning_rate`: 1e-4 - Base learning rate
- `warmup_steps`: 1,000 - Linear warmup period
- `min_lr`: 1e-5 - Minimum learning rate for cosine annealing (was 5e-4, which made the LR rise; see FIXES.md)

**Training Duration:**
- `max_iters`: 150,000 - Total training iterations
- `eval_iters`: 500 - Frequency of validation evaluation

**Batch Configuration:**
- `batch_size`: 8 - Number of sequences per batch (was 32; same tokens per optimizer update at block 512)
- `block_size`: 512 - Sequence length for training chunks (was 128; see FIXES.md)
- `gradient_accumulation_steps`: 32 - Steps before weight update

**Hardware Settings:**
- `device`: "cuda" - Target device for training
- `dtype`: "bfloat16" - Training precision
- `ptdtype`: "float32" - Dtype of the stored weights in the default `autocast` precision
- `logger`: "auto" - `auto` (W&B when logged in, else local only), `wandb`, `local` or `tensorboard`; every backend also writes the local `train_log.jsonl`
- `precision`: "autocast" - How weights, gradients and optimizer states are stored; see "Precision" below

## Precision (`precision`)

`training_config.json` and the four training stage configs (`sft`, `reward`, `ppo`, `grpo`, also in every
size preset) have a `"precision"` key. It is read in one place per stage (`TrainingConfig` for
pre-training, `alignment.cli.load_stage` for 04-07; a config without the key means `autocast`) and
validated by `core/precision.py: check_precision`, which stops with a clear message on any other value.

| Value | Weights | Gradients | fp32 master copy | AdamW m, v | Bytes per parameter |
|---|---|---|---|---|---|
| `autocast` (default) | fp32 | fp32 | none (the weights are fp32) | fp32 | 4 + 4 + 4 + 4 = 16 |
| `bf16_master` | bf16 | bf16 | in the optimizer | fp32 | 2 + 2 + 4 + 4 + 4 = 16 |
| `bf16_pure` | bf16 | bf16 | none | bf16 | 2 + 2 + 2 + 2 = 8 |

- `autocast` is the behaviour of FIXES.md section 1: fp32 weights, bf16 autocast for the forward pass on a
  GPU, fp32 on the CPU. Nothing changes when you leave it as is.
- `bf16_master` is the mixed-precision recipe taught in Stanford CS336, *Language Modeling from Scratch* (citing Micikevicius et al. 2017, "Mixed Precision Training"): the forward and
  backward passes run in bf16 (under bf16 autocast on every device, so softmax and the losses stay fp32),
  and `core/master_weights.py: MasterWeightOptimizer` copies the bf16 gradients to fp32, clips them,
  steps AdamW on fp32 master weights and rounds the result back into the bf16 weights. The masters and
  the AdamW states are saved in `training_state.pt`, so a resume continues exactly. During an update the
  fp32 copy of the gradients adds a transient 4 bytes per parameter. The small reward and value heads
  stay fp32 and are their own master.
- `bf16_pure` exists only to show what goes wrong: bf16 weights updated directly by AdamW (whose states
  are then bf16 too), so updates smaller than half a bf16 step round away and weights freeze. It is the
  same as the original code's `"ptdtype": "bfloat16"`. Do not train with it.

The bf16 modes need bfloat16 support (an Apple GPU, a recent CUDA GPU, or the CPU); on a CUDA GPU
without it they stop with a message, and they never use a GradScaler. Checkpoints keep the dtype the
model was trained in: fp32 files with `autocast`, bf16 model weights with the bf16 modes
(`best_model_params.pt`, `sft_model.pt`, the reward-model backbone, `ppo_policy.pt`, `grpo_policy.pt`).
Every loader (the next stage, `sample.py`, `evaluate_checkpoint.py`, `03_inference.ipynb`) reads either;
`load_state_dict` casts. In PPO and GRPO the frozen reference is a copy of the initial policy in the
same dtype, so the KL term starts at zero; the frozen reward model stays fp32.

## Usage

The files are read by `core/config.py` when a script asks for them (never at import time). Each loader
returns a new object, so no stage can change another stage's settings:

```python
import torch
from core.config import TrainingConfig, load_json_config, load_model_config

model_config = load_model_config(dtype=torch.float32)          # dict for Gemma3Model (weights in float32)
training_config = TrainingConfig.from_json()                   # frozen dataclass; unknown keys are rejected
sft_config = load_json_config("config/sft_config.json")        # alignment stages: dict without "_notes"
```

## Configuration Philosophy

### Model Design Choices
1. **Vocabulary Size**: Uses GPT-2's vocabulary (50K) for compatibility and fast tokenization
   - Official Gemma3 270M uses 256K vocabulary for better multilingual support
   - This implementation trades vocabulary size for training speed and efficiency
2. **Context Length**: 32K tokens enables processing of long documents (matches official)
3. **Embedding Dimension**: 640 provides a good balance between capacity and efficiency
4. **Mixed Attention**: Strategic placement of full attention layers maintains long-range modeling

### Training Strategy
1. **Learning Rate**: Conservative 1e-4 for stable training
2. **Warmup**: 1,000 steps prevents early training instability
3. **Gradient Accumulation**: 32 steps simulates larger batch sizes on limited hardware
4. **Mixed Precision**: bfloat16 speeds up training while maintaining numerical stability

## Modifying Configurations

When adjusting configurations:

### Model Architecture
- Ensure `head_dim * n_heads` is compatible with `emb_dim` if not explicitly set
- `layer_types` array must have exactly `n_layers` elements
- Sliding window should be significantly smaller than context length

### Training Parameters
- Adjust `batch_size` and `gradient_accumulation_steps` based on available GPU memory
- Scale `learning_rate` proportionally if changing effective batch size
- Ensure `device` and `dtype` are compatible with your hardware

## Performance Considerations

### Memory Usage
- Model size: ~270M parameters
- Activation memory scales with `batch_size * block_size * emb_dim`
- KV cache memory reduced by using `n_kv_groups=1` (Multi-Query Attention)

### Computational Efficiency
- Sliding window attention reduces quadratic complexity for most layers
- bfloat16 precision halves memory usage and speeds up computation
- Gradient accumulation allows training with limited GPU memory

## Size presets (`config/sizes/`)

The tutorial runs one chain of stages (pre-training, SFT, reward model, PPO, GRPO, evaluation) on a model
size you choose. Each folder in `config/sizes/` is a complete set of the seven files above, with a
`_notes` key in every file. The files in `config/` itself are not used by the presets and keep the
scripts' default behaviour.

- **`tiny`**, for the tutorial checker and CI (the whole chain in minutes, even on a CPU). Model: 2 layers, emb 64, 4 heads x 16, 1 KV head, FFN 128, window 32, context 1024 (6.5M parameters). Pre-training: 400 x 4 x 128 tokens (205k), lr 1e-3 -> 1e-4. Stages 04-08: 2,000 SFT examples, 2,000 pairs, 20 PPO / GRPO steps, 64 new tokens, 16 eval prompts.
- **`small`**, the tutorial's default, for a laptop GPU. Model: 6 layers (5 sliding + 1 global), emb 256, 4 heads x 64, 1 KV head, FFN 768, window 128, context 1024 (30M parameters). Pre-training: 5,000 x 8 x 512 tokens (20.5M), lr 1e-3 -> 1e-4. Stages 04-08: shipped SFT data, 10,000 pairs, 100 PPO / GRPO steps, 256 new tokens, 100 eval prompts.
- **`full`**, for a large GPU. Model: the real 270M (`config/model_config.json`). Pre-training: the shipped run (150,000 x 8 x 512). Stages 04-08: the shipped settings.

In `tiny` and `small` every learning rate is 10x the shipped one, and the stage logs use the `local`
logger. Every log and result path points at `runs/tutorial/<size>/<stage>/` (git-ignored); checkpoint
paths are command-line flags, and `tutorial/code/rebuild.py --print` shows the full command of each stage.
Seeds are fixed in the code and in each stage config, so on the CPU a rerun reproduces every number.
