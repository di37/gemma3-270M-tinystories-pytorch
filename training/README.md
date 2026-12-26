# Training Module

This module contains utilities for model training, including batch generation, loss computation, and configuration management.

## Components

The hyper-parameters come from `config/training_config.json` through `core/config.py: TrainingConfig`
(a frozen dataclass, read when `02_pre_training.py` starts, not at import time). Device and precision
come from `core/runtime.py: Runtime` (CUDA, then the Apple GPU, then the CPU; float32 master weights,
bf16 autocast on GPUs).

### `pre_trainer.py`
**Class: `PreTrainer`** holds the model, AdamW optimizer, scheduler and GradScaler, and runs the loop.

- `PreTrainer.from_config(config, model_config, runtime)`: builds the model with the run's seeds
  (`torch.manual_seed(123)` for the weights, then `torch.manual_seed(42)` for the batches) in float32
- `train()`: resumes if `data/models/training_state.pt` exists, then for every micro-batch:
  - every `eval_iters` micro-batches: `estimate_loss`, log, save `best_model_params.pt` if validation improved
  - forward + backward under autocast, loss divided by `gradient_accumulation_steps`
  - every `gradient_accumulation_steps` micro-batches: unscale, clip (0.5), optimizer step, scheduler step,
    and the training state after an evaluation
  - at the end: a final training state that marks the run as finished

### `batching.py`
**Class: `MemmapBatcher(block_size, batch_size, device, device_type, data_dir)`**, method `get_batch(split)`

**Returns:**
- `x`: Input sequences [batch_size, block_size]
- `y`: Target sequences (shifted by 1) [batch_size, block_size]

**Features:**
- Memory-mapped file access (minimal RAM usage)
- Random sampling from dataset
- Pinned memory for faster GPU transfer
- Recreates memmap each call to prevent memory leaks

### `loss.py`
**Class: `LossEstimator(batcher, eval_iters, runtime)`**, method `estimate_loss(model)`

**Returns:**
- Dictionary with 'train' and 'val' average losses

**Features:**
- Evaluates on both training and validation sets
- Uses inference mode for efficiency
- Averages over multiple batches for stable estimates
- Automatically switches model to eval/train mode

### `lr_schedule.py`
**Function: `build_lr_scheduler(optimizer, learning_rate, min_lr, warmup_steps, max_iters, gradient_accumulation_steps)`**
Linear warmup, then cosine decay to `min_lr`, counted in optimizer updates (see FIXES.md section 2).
SFT and the reward model use it too.

### `checkpoint.py`
**Classes: `TrainingCheckpoint(path)`** (`save`, `load`, `exists`) and **`TrainingState`** (epoch, best validation
loss, loss history). The state file also stores the random-number generators, so a resumed run draws the
same batches.

### `__init__.py`
Exports `PreTrainer`, `MemmapBatcher`, `LossEstimator`, `TrainingCheckpoint`, `TrainingState` and
`build_lr_scheduler`.

## Training Pipeline

```python
from architecture import load_model_config
from core.config import TrainingConfig
from core.runtime import Runtime
from training import PreTrainer

config = TrainingConfig.from_json()                      # config/training_config.json
runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype)
PreTrainer.from_config(config, load_model_config(), runtime).train()
```

This is all `02_pre_training.py` does. The loop itself, in `PreTrainer.train`:

```python
for epoch in range(start_iter, max_iters):
    if epoch % eval_iters == 0 and epoch != 0:
        self._evaluate(epoch, run)          # estimate_loss, log, save the best weights
    self._micro_step(epoch, run)            # forward + backward of one micro-batch
    if self._is_update_step(epoch):
        self._optimizer_update(epoch, run)  # unscale, clip, step, scheduler.step()
```

## Optimization Techniques

### Mixed Precision Training
- Uses bfloat16 for faster computation
- GradScaler for float16 (automatic)
- Maintains float32 master weights

### Gradient Accumulation
- Simulates larger batch sizes
- 32 micro-batches × 8 sequences × 512 tokens = 131,072 tokens per optimizer update
- Reduces memory requirements

### Learning Rate Schedule
1. **Linear Warmup**: 0 → learning_rate over 1000 steps
2. **Cosine Annealing**: learning_rate → min_lr over remaining steps

### Gradient Clipping
- Maximum gradient norm: 0.5
- Prevents exploding gradients
- Stabilizes training

## Memory Optimization

### Data Loading
- Memory-mapped files don't load full dataset
- Only accessed portions cached by OS
- Allows training on large datasets

### Batch Processing
- Pinned memory for async GPU transfer
- Efficient tensor creation from numpy
- Non-blocking GPU operations

### Model Training
- Gradient accumulation reduces peak memory
- Mixed precision halves activation memory
- `set_to_none=True` in optimizer.zero_grad()

## Monitoring with Weights & Biases

`core/run_logger.py: RunLogger` logs to W&B when you are logged in and otherwise to
`data/models/train_log.jsonl` (one JSON object per line), with the same values:

```python
with RunLogger(backend="auto", project="pretraining-gemma3_270b", config=config.logged_hyperparameters()) as run:
    run.watch(model, log_freq=100)
    run.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
             "learning_rate": current_lr, "best_val_loss": best_val_loss}, step=epoch)
```

## Performance Tips

### Hardware Requirements
- **GPU**: NVIDIA GPU with 24GB+ VRAM recommended
- **RAM**: 16GB+ for data preprocessing
- **Storage**: SSD for faster data loading

### Training Speed
- ~10 hours for full 150K iterations over A6000
- Checkpoint regularly to resume training

### Debugging
- Start with smaller `max_iters` for testing
- Monitor gradient norms for instability
- Check validation loss for overfitting