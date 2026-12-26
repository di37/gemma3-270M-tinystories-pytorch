# Chapter 3 — Pre-training

> You will understand every line of the pre-training loop, prove its tricky parts with small experiments, run it end to end on a tiny model (including a crash and a resume), and know exactly how to launch and watch the real 270M run on the DGX.

**Time:** ~50 min reading, ~10 min running.  **Prerequisite:** [Chapter 2 — Preparing TinyStories](02-data.md).

## Why this matters

Pre-training is where the model learns English and what a TinyStories story looks like. Everything after it (fine-tuning, the reward model, PPO, GRPO) only reshapes what pre-training learned. It is also the most expensive step in this repo: on this Mac the full run would take about 68.5 hours, so you want to understand the loop before you spend two or three days of GPU time on it.

Several of the fixes in `FIXES.md` live in this loop: fp32 master weights (section 1), the learning-rate schedule (section 2), resume (section 6), and the order of un-scaling and clipping on the fp16 path (section 8). The first two are mistakes that do not crash: the run finishes, the loss goes down, and the model is quietly worse than it should be. This chapter shows you each of them with a small experiment you can run in seconds, and runs a real crash and resume.

## The idea

A language model is trained to predict the next token. [`training/batching.py`](../training/batching.py) (`MemmapBatcher.get_batch`) picks random windows of `block_size` tokens from `train.bin`. The input `X` is the window and the target `y` is the same window shifted one token to the left. The model outputs a score (a logit) for every vocabulary token at every position, and the loss is the cross-entropy between those scores and the true next tokens. An untrained model spreads its guess evenly over 50,257 tokens, so its loss starts near ln 50257 = 10.82.

The training loop repeats four things: draw a batch, compute the loss, backpropagate, update the weights. This repo adds five pieces around that core, and each one has a reason:

- **Gradient accumulation** gives a large effective batch on a GPU that cannot hold it at once.
- **Gradient clipping** stops one bad batch from throwing the weights far away.
- **Mixed precision** runs the heavy matrix maths in 16-bit floats for speed, while keeping the weights in 32-bit floats so small updates are not lost.
- **A learning-rate schedule** starts gently, trains at the peak rate, then slows down to settle.
- **Evaluation, best-model saving and resume** tell you how the run is going, keep the best weights, and let a run survive a crash.

One naming note before the code: the loop variable in [`training/pre_trainer.py`](../training/pre_trainer.py) is called `epoch` (the original code's name), but it counts **micro-batches**, not passes over the data. This chapter says "micro-batch" for it.

## Code tour

### How the pieces fit

[`02_pre_training.py`](../02_pre_training.py) is a thin entry point. Its whole job is three lines in `main`:

```python
config = TrainingConfig.from_json()
runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype)
PreTrainer.from_config(config, load_model_config(), runtime).train()
```

- [`core/config.py`](../core/config.py): `TrainingConfig` is a frozen dataclass holding the training settings; `load_model_config` reads the model shape. Configs are read when called, never at import time.
- [`core/runtime.py`](../core/runtime.py): `Runtime` decides the device, the autocast dtype and the weight dtype.
- [`training/pre_trainer.py`](../training/pre_trainer.py): `PreTrainer` owns the model, optimizer, scheduler and GradScaler, and runs the loop.
- `PreTrainer` uses four helpers: [`training/batching.py`](../training/batching.py) (`MemmapBatcher`, the batches), [`training/loss.py`](../training/loss.py) (`LossEstimator`, the evaluations), [`training/lr_schedule.py`](../training/lr_schedule.py) (`build_lr_scheduler`) and [`training/checkpoint.py`](../training/checkpoint.py) (`TrainingCheckpoint`, resume), plus [`core/run_logger.py`](../core/run_logger.py) (`RunLogger`).

### The configuration

[`config/training_config.json`](../config/training_config.json) is read by `TrainingConfig.from_json()`, which refuses unknown or missing keys with a clear message:

```json
{
  "learning_rate": 1e-4,
  "max_iters": 150000,
  "warmup_steps": 1000,
  "min_lr": 1e-5,
  "eval_iters": 500,
  "batch_size": 8,
  "block_size": 512,
  "gradient_accumulation_steps": 32,
  "device": "cuda",
  "dtype": "bfloat16",
  "ptdtype": "float32",
  "logger": "auto"
}
```

A **micro-batch** is one forward and backward pass: `batch_size` x `block_size` = 8 x 512 = 4,096 tokens. An **optimizer update** is one call to `optimizer.step()`, which happens after `gradient_accumulation_steps` = 32 micro-batches. You can check the totals with a few lines of Python:

```python
import math
batch, block, accum, max_iters = 8, 512, 32, 150_000
train_tokens = 473_992_236
per_update = batch * block * accum
updates = math.ceil(max_iters / accum)
total = max_iters * batch * block
print(f"tokens per micro-batch : {batch*block:,}")
print(f"tokens per update      : {per_update:,}")
print(f"optimizer updates      : {updates:,}")
print(f"tokens seen in total   : {total:,}")
print(f"passes over train.bin  : {total / train_tokens:.2f}")
```

```text
tokens per micro-batch : 4,096
tokens per update      : 131,072
optimizer updates      : 4,688
tokens seen in total   : 614,400,000
passes over train.bin  : 1.30
```

So `max_iters` = 150,000 micro-batches is 4,688 updates (150,000 / 32 = 4,687.5, rounded up), about 614M tokens, or 1.3 passes over the 473,992,236 training tokens from Chapter 2. The other keys:

- `learning_rate` is the peak learning rate; `min_lr` is where the cosine decay ends.
- `warmup_steps` is the warmup length, counted in micro-batches (1,000 micro-batches = 32 updates).
- `eval_iters` is both how often to evaluate (every 500 micro-batches) and how many batches each evaluation uses per split (500). More on this below.
- `device` and `dtype` are the CUDA defaults. `Runtime.resolve` calls `select_device_and_dtype` in [`core/runtime.py`](../core/runtime.py), which picks `cuda` if present (bf16 if the GPU supports it, otherwise fp16), then the Apple GPU `mps` with bf16, then the CPU in plain fp32.
- `ptdtype` is the dtype the **weights** are stored in (`TrainingConfig.param_dtype`, passed on as `runtime.param_dtype`). It stays `float32`.
- `logger` is `auto`, `wandb` or `local`.

### Model and optimizer

`PreTrainer.from_config` builds the model with fixed seeds, and `PreTrainer.__init__` builds the optimizer. The constants at the top of [`training/pre_trainer.py`](../training/pre_trainer.py) hold the original values (`MODEL_INIT_SEED = 123`, `DATA_SEED = 42`, `ADAMW_BETAS = (0.9, 0.95)`, `WEIGHT_DECAY = 0.1`, `ADAMW_EPS = 1e-9`, `GRAD_CLIP = 0.5`):

```python
torch.manual_seed(MODEL_INIT_SEED)
model = Gemma3Model({**model_config, "dtype": runtime.param_dtype})  # FIX: float32 master weights
# For reproducibility
torch.set_default_device(runtime.device)
torch.manual_seed(DATA_SEED)
...
self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, betas=ADAMW_BETAS,
                                   weight_decay=WEIGHT_DECAY, eps=ADAMW_EPS)
```

**AdamW** keeps two running averages per weight: the mean of recent gradients (decay `beta1` = 0.9) and the mean of their squares (decay `beta2` = 0.95). It moves each weight by roughly `lr` times "average gradient divided by its typical size", so every weight takes steps of a similar size regardless of its gradient scale. `beta2` = 0.95 (lower than the PyTorch default 0.999) makes the second average react faster, which is common for transformer pre-training. `weight_decay` = 0.1 shrinks every weight a little towards zero on each update; the "W" in AdamW means this decay is applied directly to the weight rather than mixed into the gradient. Here it applies to every parameter, including embeddings and norm weights, because `model.parameters()` goes in as one group. `eps` = 1e-9 only prevents division by zero.

Adam keeps two extra numbers per weight, so the optimizer state is twice the size of the model. That is why the resume file in this chapter is about three times the size of the weights file.

### The loop and gradient accumulation

Here is the heart of `PreTrainer.train`, then the two methods it calls for every micro-batch and every update (logging set-up and evaluation left out):

```python
for epoch in tqdm(range(self.start_iter, max_iters), initial=self.start_iter, total=max_iters):
    if epoch % self.config.eval_iters == 0 and epoch != 0:
        self._evaluate(epoch, run)
    self._micro_step(epoch, run)
    if self._is_update_step(epoch):
        self._optimizer_update(epoch, run)
self._finish()
```

```python
def _micro_step(self, epoch: int, run: RunLogger) -> None:
    X, y = self.batcher.get_batch("train")
    X, y = X.to(self.runtime.device), y.to(self.runtime.device)
    with self.runtime.autocast():
        logits, loss = self.model(X, y)
        loss = loss / self.config.gradient_accumulation_steps
        self.scaler.scale(loss).backward()
        run.log({"batch_loss": loss.item()}, step=epoch)

def _is_update_step(self, epoch: int) -> bool:
    return (epoch + 1) % self.config.gradient_accumulation_steps == 0 or epoch + 1 == self.config.max_iters

def _optimizer_update(self, epoch: int, run: RunLogger) -> None:
    self.scaler.unscale_(self.optimizer)  # FIX: clip the real gradients, not fp16-scaled ones (no-op for bf16)
    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=GRAD_CLIP)
    run.log({"grad_norm": grad_norm}, step=epoch)
    self.scaler.step(self.optimizer)
    self.scaler.update()
    self.optimizer.zero_grad(set_to_none=True)
    self.scheduler.step()  # FIX: once per optimizer update, not per micro-batch
    if self.save_pending:  # ADDED (resume): gradients are zero here, so the saved state is exact
        self._save_state(epoch)
        self.save_pending = False
```

(Docstrings and a comment are trimmed from these excerpts.)

`.backward()` **adds** into each parameter's `.grad`; it does not overwrite. The code relies on that: it calls `backward()` 32 times and only then steps and clears the gradients. Each micro-batch's loss is divided by 32 first, so the sum of 32 gradients equals the gradient of the **mean** loss over all 32 micro-batches, exactly as if you had one batch of 256 sequences. Experiment 1 below proves this.

Two consequences you will see in the logs. First, `batch_loss` is logged **after** the division, so it is the real loss divided by 32: a logged 0.34 means a loss of about 10.9. Second, 150,000 is not a multiple of 32, so the last update (triggered by `epoch + 1 == max_iters` in `_is_update_step`) uses only 16 micro-batches.

### Gradient clipping

`clip_grad_norm_(self.model.parameters(), max_norm=GRAD_CLIP)` (0.5) treats all gradients as one long vector. If its length (the L2 norm) is above 0.5, it scales every gradient down so the length is exactly 0.5; otherwise it changes nothing. The direction of the update stays the same, only its size is capped. One unusual batch can produce a huge gradient early in training; clipping keeps it from wrecking the weights. The returned `grad_norm` is the length **before** clipping, which is what the log records. A grad norm that sits far above 0.5 for a long time means nearly every update is being clipped.

### Mixed precision: fp32 weights, bf16 maths

A floating-point number has a sign bit, exponent bits (the range: how large or small it can be) and mantissa bits (the precision: how many significant digits). The three formats in this repo, as `torch.finfo` describes them:

```python
import torch
for name, dt, bits in [('float32', torch.float32, '1 + 8 + 23'), ('bfloat16', torch.bfloat16, '1 + 8 + 7'), ('float16', torch.float16, '1 + 5 + 10')]:
    f = torch.finfo(dt)
    print(f'{name:9s} sign+exp+mantissa={bits:11s} eps={f.eps:.3g}  max={f.max:.3g}  smallest normal={f.tiny:.3g}')
print('1e-8 in fp16:', torch.tensor(1e-8, dtype=torch.float16).item(), ' in bf16:', torch.tensor(1e-8, dtype=torch.bfloat16).item())
```

```text
float32   sign+exp+mantissa=1 + 8 + 23  eps=1.19e-07  max=3.4e+38  smallest normal=1.18e-38
bfloat16  sign+exp+mantissa=1 + 8 + 7   eps=0.00781  max=3.39e+38  smallest normal=1.18e-38
float16   sign+exp+mantissa=1 + 5 + 10  eps=0.000977  max=6.55e+04  smallest normal=6.1e-05
1e-8 in fp16: 0.0  in bf16: 1.0011717677116394e-08
```

`eps` is the gap between 1.0 and the next number the format can store. Read it like this: **bf16** has the same range as fp32 but only about 3 significant digits; **fp16** has more precision than bf16 but a tiny range, so a small gradient such as 1e-8 becomes 0. That underflow is why fp16 training needs a **GradScaler**: it multiplies the loss by a large factor before `backward()` so the gradients stay representable, then divides them back before the optimizer step. bf16 has fp32's range, so it needs no scaler. In this code `torch.amp.GradScaler('cuda', enabled=runtime.uses_grad_scaler)` (true only for float16 autocast) is switched off on the DGX (bf16) and on the Mac (bf16); `scaler.scale`, `scaler.unscale_`, `scaler.step` and `scaler.update` then simply pass through. On the fp16 path the order matters: `scaler.unscale_(optimizer)` runs **before** `clip_grad_norm_`, so the clip measures the real gradients. Clipping scaled gradients (the original order) would compare a norm inflated by the scale factor (65,536 at the start, PyTorch's default) with 0.5.

**Autocast** (`Runtime.autocast()` in [`core/runtime.py`](../core/runtime.py), a no-op on the CPU) runs selected operations, mainly matrix multiplications, in bf16 while the weights stay fp32. That is where the speed comes from. The weights themselves are the **master weights**: the copy the optimizer updates.

The original code built the model with `model_config["dtype"] = torch.bfloat16`, so the master weights themselves were bf16. Here is why that is a trap. This snippet runs ten AdamW steps at lr 1e-4 on four weights that start at 1.0, once in each format:

```python
import torch

for dtype in (torch.float32, torch.bfloat16):
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.full((4,), 1.0, dtype=dtype))
    opt = torch.optim.AdamW([w], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-9)
    for _ in range(10):
        opt.zero_grad()
        loss = (w * torch.randn(4, dtype=dtype)).sum()   # any gradient will do
        loss.backward()
        opt.step()
    print(f"{str(dtype):15s} after 10 AdamW steps: {w.detach().float().tolist()}")

print("gap between 1.0 and the next bf16 number:", (torch.nextafter(torch.tensor(1.0, dtype=torch.bfloat16), torch.tensor(2.0, dtype=torch.bfloat16)) - 1).item())
print("gap between 1.0 and the next fp32 number:", torch.finfo(torch.float32).eps)
print("1.0 + 1e-4 in bf16:", (torch.tensor(1.0, dtype=torch.bfloat16) + 1e-4).item())
```

```text
torch.float32   after 10 AdamW steps: [0.9999849200248718, 1.0000401735305786, 1.0004849433898926, 0.9996242523193359]
torch.bfloat16  after 10 AdamW steps: [1.0, 1.0, 1.0, 1.0]
gap between 1.0 and the next bf16 number: 0.0078125
gap between 1.0 and the next fp32 number: 1.1920928955078125e-07
1.0 + 1e-4 in bf16: 1.0
```

Each AdamW step moves a weight by about `lr` = 1e-4. Near 1.0, bf16 can only store steps of 0.0078, so 1.0 + 1e-4 rounds straight back to 1.0. Ten updates, zero movement. In the real model the embedding rows start around ±1, so they barely trained. fp32 stores steps of 1.2e-7 and keeps every update. The fix is one line in `PreTrainer.from_config`: build the model with `runtime.param_dtype` (fp32) and let autocast do the bf16 maths.

### The learning-rate schedule

[`training/lr_schedule.py`](../training/lr_schedule.py) (`build_lr_scheduler`) chains two PyTorch schedulers: `LinearLR` for warmup, then `CosineAnnealingLR` down to `min_lr`.

```python
total_updates = math.ceil(max_iters / gradient_accumulation_steps)
warmup_updates = max(1, math.ceil(warmup_steps / gradient_accumulation_steps))
scheduler_warmup = LinearLR(optimizer, total_iters=warmup_updates)
scheduler_decay = CosineAnnealingLR(optimizer, T_max=max(1, total_updates - warmup_updates), eta_min=min_lr)
scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_updates])
```

**Warmup** raises the learning rate over the first updates, because Adam's running averages are unreliable until they have seen a few gradients. `LinearLR`'s default starts at one third of the peak, not at zero. **Cosine decay** then lowers the rate along half a cosine wave, quickly in the middle and gently near the end, so the model settles into a good minimum. The function converts `warmup_steps` and `max_iters` from micro-batches into updates, and it refuses a `min_lr` at or above `learning_rate`.

To see the fix, build both schedules and read the rate the optimizer uses at a few updates. The original schedule had `min_lr` 5e-4 and was stepped on every micro-batch:

```python
import torch
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR
from training.lr_schedule import build_lr_scheduler

def new_opt():
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)

opt = new_opt()   # shipped: stepped once per optimizer update
sched, total_updates = build_lr_scheduler(opt, 1e-4, 1e-5, 1000, 150_000, 32)
shipped = []
for u in range(total_updates):
    shipped.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()

opt = new_opt()   # original: min_lr 5e-4, stepped on every micro-batch
warm = LinearLR(opt, total_iters=1000)
decay = CosineAnnealingLR(opt, T_max=150_000 - 1000, eta_min=5e-4)
sched = SequentialLR(opt, schedulers=[warm, decay], milestones=[1000])
original = []
for m in range(150_000):
    original.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()

print(f"optimizer updates: {total_updates}")
print(f"{'update':>6} {'micro-batch':>11} {'shipped LR':>11} {'original LR':>12}")
for u in [0, 1, 16, 31, 32, 100, 1000, 2344, 3500, 4687]:
    print(f"{u:>6} {u*32:>11} {shipped[u]:>11.2e} {original[u*32]:>12.2e}")
print(f"max shipped LR {max(shipped):.2e}; max original LR {max(original):.2e}")
```

Save it as `lr_compare.py` anywhere and run it from the repo root with `PYTHONPATH=. .venv/bin/python -W ignore path/to/lr_compare.py`:

```text
optimizer updates: 4688
update micro-batch  shipped LR  original LR
     0           0    3.33e-05     3.33e-05
     1          32    3.54e-05     3.55e-05
    16         512    6.67e-05     6.75e-05
    31         992    9.79e-05     9.95e-05
    32        1024    1.00e-04     1.00e-04
   100        3200    1.00e-04     1.00e-04
  1000       32000    9.07e-05     1.41e-04
  2344       75008    5.55e-05     2.98e-04
  3500      112000    2.37e-05     4.39e-04
  4687      149984    1.00e-05     5.00e-04
max shipped LR 1.00e-04; max original LR 5.00e-04
```

The warmups match: both reach the peak after about 1,000 micro-batches. The original's per-micro-batch stepping was consistent with its own units, since its warmup and `T_max` were also counted in micro-batches. The real damage was `min_lr` 5e-4: after the peak, the "decay" climbed to five times the peak learning rate by the end. You can see the same rise in the original run's learning-rate plot in [`results/README.md`](../results/README.md). The shipped schedule decays from 1e-4 to 1e-5 as intended, and it counts updates, the unit the optimizer actually sees.

### Evaluation and the best model

[`training/loss.py`](../training/loss.py) (`LossEstimator.estimate_loss`) switches the model to eval mode, then for each split (`EVAL_SPLITS = ("train", "val")`) draws `eval_iters` fresh random batches and averages their losses:

```python
for split in EVAL_SPLITS:
    losses = torch.zeros(self.eval_iters)
    for k in range(self.eval_iters):
        X, Y = self.batcher.get_batch(split)
        with self.runtime.autocast():
            logits, loss = model(X, Y)
        losses[k] = loss.item()
    out[split] = losses.mean()
```

`PreTrainer._evaluate` calls it when `epoch % eval_iters == 0 and epoch != 0`. Because `eval_iters` is both the interval and the batch count, every 500 micro-batches the run does 2 x 500 = 1,000 forward passes. That happens 299 times (at 500, 1,000, ... 149,500), so evaluation costs 299,000 forward passes against 150,000 training micro-batches. Measured on this Mac, that is 26.5 h of the 68.5 h total. You chose to keep it as in the original, and it does buy very smooth loss curves: each point averages 2M tokens.

`_evaluate` prints the two `Epoch ...` and `The current learning rate ...` lines and logs the losses. If the validation loss is the lowest so far, it saves the weights to `data/models/best_model_params.pt` (`BEST_MODEL_PATH`) as a plain `state_dict`. For the full model that file is about 660 MB (164.7M parameters x 4 bytes). The last evaluation is at micro-batch 149,500, so the final 500 micro-batches are trained but never evaluated, and `best_model_params.pt` cannot include them. (The final `training_state.pt`, described next, does hold the weights from the very end.)

### Resume

[`training/checkpoint.py`](../training/checkpoint.py) has two classes. `TrainingState` is a small frozen dataclass: the last finished micro-batch (`epoch`), the best validation loss and both loss lists. `TrainingCheckpoint` owns the file `data/models/training_state.pt`: `save` writes the model, optimizer, scheduler and GradScaler state dicts, the `TrainingState` fields, and the random-number state of the CPU, CUDA and Apple GPU generators; `load` puts all of it back. The write goes through `atomic_torch_save` in [`core/io.py`](../core/io.py): it writes `training_state.pt.tmp` and renames it, so a crash mid-save never destroys the last good file.

The timing of the save is the subtle part. An evaluation happens in the middle of an accumulation window: some micro-batches have already added gradients into `.grad`, and `state_dict()` does not save `.grad`. So the evaluation only sets `save_pending = True`, and the save happens right after the **next** optimizer update, when the gradients have just been zeroed:

```python
self.scheduler.step()  # FIX: once per optimizer update, not per micro-batch
if self.save_pending:  # ADDED (resume): gradients are zero here, so the saved state is exact
    self._save_state(epoch)
    self.save_pending = False
```

On restart, `PreTrainer._resume` calls `TrainingCheckpoint.load`, which restores all of it, and the loop starts at the saved micro-batch + 1, which is always the first micro-batch of a fresh accumulation window. Restoring the random-number state matters because `MemmapBatcher.get_batch` picks its windows with `torch.randint`: with the generators put back exactly as they were, the resumed run draws the same batches an uninterrupted run would have drawn, so the two runs follow the same path. You will check this below.

When the loop completes, `PreTrainer._finish` writes one last state at micro-batch `max_iters - 1`. That marks the run as finished: launching the script again restores it, finds nothing left to train, and says so instead of re-training anything.

```python
max_iters = self.config.max_iters
if self.start_iter < max_iters:
    self._save_state(max_iters - 1)
else:
    print(f"[resume] the run already finished all {max_iters} micro-batches; "
          f"delete {self.checkpoint.path} to start over")
```

### Logging

[`core/run_logger.py`](../core/run_logger.py) (`RunLogger`, shared with the alignment stages) mirrors the W&B API (`watch`, `log`). With `"logger": "auto"` it uses W&B only if the `wandb` package is installed **and** you are logged in (`WANDB_API_KEY` or `~/.netrc`); otherwise it writes one JSON object per line to `data/models/train_log.jsonl` and prints `[logger] W&B not configured; ...`. When resuming, the local file is appended to, not overwritten. Infinite or NaN values (such as the starting best validation loss, `inf`) are written as `null`, so every line is strict JSON that any tool can parse.

## Run it

### The tests for these fixes

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_fixes.py tests/test_resume.py tests/test_pretraining.py
```

```text
........................                                                 [100%]
24 passed in 6.42s
```

The whole suite (`.venv/bin/python -m pytest -q -p no:cacheprovider tests`) gives `90 passed in 36.13s`.

### A tiny run, a crash and a resume

The script reads `config/...` and writes `data/models/...` relative to the folder you run it from, so the safe way to try it is a scratch copy of the repo with a tiny model. Do not run it in your clone: it would put files in `data/models/`. Copy the code and link the two big data files instead of copying them:

```bash
REPO=/path/to/gemma3-ppo-rlhf
RUN=/path/to/scratch/ch03
mkdir -p $RUN/repo
rsync -a --exclude .venv --exclude .git --exclude '*.bin' --exclude __pycache__ --exclude .ruff_cache --exclude data/instruct $REPO/ $RUN/repo/
ln -s $REPO/data/processed_datasets/train.bin $RUN/repo/data/processed_datasets/train.bin
ln -s $REPO/data/processed_datasets/validation.bin $RUN/repo/data/processed_datasets/validation.bin
```

Then replace the two configs in `$RUN/repo/config/`. The model has 2 layers and a 64-wide embedding; the run is 400 micro-batches with an evaluation every 40. The learning rate is 10x the real one so that a few hundred steps show visible progress.

```json
{
    "vocab_size": 50257, "context_length": 1024, "emb_dim": 64, "n_heads": 4, "n_layers": 2,
    "hidden_dim": 128, "head_dim": 16, "qk_norm": true, "n_kv_groups": 1,
    "rope_local_base": 10000.0, "rope_base": 1000000.0, "sliding_window": 32,
    "layer_types": ["sliding_attention", "full_attention"],
    "dtype": "bfloat16", "query_pre_attn_scalar": 16
}
```

```json
{
  "learning_rate": 1e-3, "max_iters": 400, "warmup_steps": 16, "min_lr": 1e-4,
  "eval_iters": 40, "batch_size": 4, "block_size": 128, "gradient_accumulation_steps": 4,
  "device": "cuda", "dtype": "bfloat16", "ptdtype": "float32", "logger": "local"
}
```

Start it, and press Ctrl-C shortly after the `Epoch 200` evaluation. (I sent the Ctrl-C from a small helper script so the moment was repeatable; at a terminal you just press the keys.) `-u` turns off Python's output buffering, so the evaluation lines appear as they happen even when you redirect the output to a file.

```bash
cd $RUN/repo
$REPO/.venv/bin/python -u 02_pre_training.py
```

```text
[logger] W&B not configured; logging to data/models/train_log.jsonl
Epoch 40: train loss 10.7019, val loss 10.7013
The current learning rate: 0.00099
...
Epoch 200: train loss 9.0342, val loss 9.0186
The current learning rate: 0.00058
 57%|█████▋    | 229/400 [00:12<00:09, 18.29it/s]
Traceback (most recent call last):
  File ".../02_pre_training.py", line 26, in <module>
    main()
  File ".../02_pre_training.py", line 22, in main
    PreTrainer.from_config(config, load_model_config(), runtime).train()
  File ".../training/pre_trainer.py", line 138, in train
    self._micro_step(epoch, run)
  File ".../training/pre_trainer.py", line 185, in _micro_step
    run.log({"batch_loss": loss.item()}, step=epoch)
...
KeyboardInterrupt
```

The traceback walks down the layers from the entry point: `main` in the script, `PreTrainer.train`, then `_micro_step`. The Ctrl-C landed during micro-batch 229, so the last micro-batch this session finished (and logged) was 228. The evaluation at 200 set `save_pending`, and the next update finished at micro-batch 203, so that is what `training_state.pt` holds. Loading the file confirms it (`scheduler last_epoch` counts updates: 204 / 4 = 51):

```bash
$REPO/.venv/bin/python -c "import torch; s=torch.load('data/models/training_state.pt', weights_only=False); print('saved epoch', s['epoch'], 'best', s['best_val_loss'], 'scheduler last_epoch', s['scheduler']['last_epoch'])"
```

```text
saved epoch 203 best 9.018632888793945 scheduler last_epoch 51
```

Now run the same command again:

```text
[logger] W&B not configured; logging to data/models/train_log.jsonl
[resume] continuing at micro-batch 204 (best val loss 9.0186)
 51%|█████     | 204/400 [00:00<?, ?it/s]
...
100%|██████████| 400/400 [00:08<00:00, 22.37it/s]
```

Micro-batches 204 to 228 are trained a second time; nothing else is lost. Here are the evaluations after the resume next to a run of the same config that was never interrupted:

| Micro-batch | Uninterrupted val loss | Resumed val loss |
|---|---|---|
| 240 | 8.7536 | 8.7536 |
| 280 | 8.5602 | 8.5601 |
| 320 | 8.4308 | 8.4309 |
| 360 | 8.3395 | 8.3394 |

The resumed run follows the uninterrupted one: because the random-number state was restored, it drew the same batches. The last-digit differences (8.5602 against 8.5601, for example) come from the GPU itself: bf16 matrix maths on a GPU is not bit-for-bit repeatable from run to run. The log shows the same thing one batch at a time. Micro-batch 204 was trained in both sessions of the interrupted run, and in the uninterrupted run:

```bash
grep '"step": 204, "batch' data/models/train_log.jsonl
```

```text
{"step": 204, "batch_loss": 2.2688140869140625}
{"step": 204, "batch_loss": 2.2688140869140625}
```

The same micro-batch in the uninterrupted run's log was `{"step": 204, "batch_loss": 2.26898193359375}`: the same batch, with the same tiny GPU difference. As this shows, the log keeps both copies of micro-batches 204 to 228, one from each session. The evaluations are in the log as JSON too:

```bash
grep '"val_loss"' data/models/train_log.jsonl | head -1
grep '"val_loss"' data/models/train_log.jsonl | tail -2
```

```text
{"step": 40, "epoch": 40, "train_loss": 10.701876640319824, "val_loss": 10.70129680633545, "learning_rate": 0.0009913533761814533, "best_val_loss": null}
{"step": 320, "epoch": 320, "train_loss": 8.422673225402832, "val_loss": 8.430865287780762, "learning_rate": 0.00019299099686894425, "best_val_loss": 8.560140609741211}
{"step": 360, "epoch": 360, "train_loss": 8.316932678222656, "val_loss": 8.33941650390625, "learning_rate": 0.00012388144172720253, "best_val_loss": 8.430865287780762}
```

`best_val_loss` in an evaluation line is the best **before** that evaluation, so the first one is `null` (the best so far was still infinite). Every line parses as strict JSON; a check with Python's `json.loads`, set to reject `Infinity` and `NaN`, read all 551 lines.

Finally, run the same command a third time, on the finished run:

```text
[logger] W&B not configured; logging to data/models/train_log.jsonl
[resume] continuing at micro-batch 400 (best val loss 8.3394)
100%|██████████| 400/400 [00:00<?, ?it/s]
100%|██████████| 400/400 [00:00<?, ?it/s]
[resume] the run already finished all 400 micro-batches; delete data/models/training_state.pt to start over
```

The final state saved at micro-batch 399 means there is nothing left to do, so no micro-batch is trained and nothing is saved. The `continuing at micro-batch 400` line is printed first because `PreTrainer._resume` always reports the restored position; the last line is the one that tells you the run is complete. To start a fresh run, delete `data/models/training_state.pt`.

### The real model's speed

This snippet runs a few micro-batches of the full config through the real model exactly as `PreTrainer` does (the same `TrainingConfig`, `Runtime` and `MemmapBatcher`; fp32 weights, bf16 autocast, real data):

```python
# Time a few micro-batches of the FULL config, exactly as PreTrainer runs them.
import time, torch
from architecture import Gemma3Model, load_model_config
from core.config import TrainingConfig
from core.runtime import Runtime
from training import MemmapBatcher

config = TrainingConfig.from_json()
runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype)
model = Gemma3Model(load_model_config(dtype=runtime.param_dtype)).to(runtime.device)
batcher = MemmapBatcher(config.block_size, config.batch_size, runtime.device, runtime.device_type)
print(f"device {runtime.device}, autocast {runtime.dtype}, weights {runtime.param_dtype}, "
      f"parameters {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
print(f"micro-batch {config.batch_size} x {config.block_size} = {config.batch_size*config.block_size} tokens")

def micro_batch():
    X, y = batcher.get_batch("train")
    with runtime.autocast():
        _, loss = model(X, y)
        (loss / config.gradient_accumulation_steps).backward()
    return loss.item()          # .item() waits for the GPU, so the timing is honest

for _ in range(2):              # warm-up: first calls compile GPU kernels
    micro_batch()
t0 = time.perf_counter(); n = 5
for _ in range(n):
    loss = micro_batch()
dt = (time.perf_counter() - t0) / n
print(f"loss {loss:.3f} (ln 50257 = 10.825)")
print(f"{dt*1000:.0f} ms per micro-batch, {config.batch_size*config.block_size/dt:,.0f} tokens/s")
if runtime.device == "mps":
    print(f"GPU memory in use: {torch.mps.driver_allocated_memory()/1e9:.1f} GB")
```

Run it from the repo root (it uses the real configs) with `PYTHONPATH=. .venv/bin/python path/to/time_full.py`:

```text
device mps, autocast bfloat16, weights torch.float32, parameters 164.7M
micro-batch 8 x 512 = 4096 tokens
loss 10.940 (ln 50257 = 10.825)
1093 ms per micro-batch, 3,749 tokens/s
GPU memory in use: 11.7 GB
```

The initial loss is just above ln 50257, as expected for random weights (the snippet does not fix the seed, so this number changes from run to run). Five micro-batches is a short sample; a longer measurement on the same Mac gave 1,008 ms per micro-batch (about 4,060 tokens/s, 12.7 GB). The model has 164.7M parameters, not 270M, because it uses the GPT-2 vocabulary (50,257 tokens) instead of Gemma's 262k, and the embedding and output layers shrink with it. When I ran this snippet while other jobs were using the GPU it reported 2,320 and 2,550 ms, so time things on an idle machine.

## Experiments

**1. Gradient accumulation is exact.** One batch of 32 against four micro-batches of 8 with the loss divided by 4:

```python
import torch
torch.manual_seed(0)
w = torch.nn.Parameter(torch.randn(3))
x, y = torch.randn(32, 3), torch.randn(32)
loss_fn = lambda xb, yb: ((xb @ w - yb) ** 2).mean()

loss_fn(x, y).backward()                      # one big batch of 32
big = w.grad.clone(); w.grad = None

for xb, yb in zip(x.split(8), y.split(8)):    # 4 micro-batches of 8, loss / 4 each
    (loss_fn(xb, yb) / 4).backward()          # .backward() ADDS into w.grad
print("one batch of 32   :", big.tolist())
print("4 x 8, loss / 4   :", w.grad.tolist())
```

```text
one batch of 32   : [2.5674452781677246, -0.10364261269569397, -3.635316848754883]
4 x 8, loss / 4   : [2.5674452781677246, -0.10364261269569397, -3.6353166103363037]
```

The two agree to the last digit or two of float32 rounding.

**2. The bf16 trap inside the real loop.** In two more scratch copies, set the tiny run back to the real learning rate (`"learning_rate": 1e-4`, `"min_lr": 1e-5`) and change only `ptdtype`. Validation loss at a few evaluations:

| Micro-batch | `"ptdtype": "float32"` | `"ptdtype": "bfloat16"` |
|---|---|---|
| 40 | 10.9760 | 10.9999 |
| 120 | 10.9009 | 10.9755 |
| 200 | 10.8408 | 10.9612 |
| 280 | 10.8072 | 10.9577 |
| 360 | 10.7958 | 10.9606 |

With fp32 master weights the loss keeps falling; with bf16 weights it stalls by micro-batch 200, because most updates round away. At the 10x learning rate (1e-3) the gap was much smaller (8.3395 against 8.4353 at micro-batch 360): bigger steps survive rounding. That is exactly the point: the real run uses 1e-4 and decays to 1e-5, where bf16 weights lose almost everything.

**3. What `eval_iters` really costs.** Count the evaluation forward passes for a few values:

```python
max_iters = 150_000
for eval_iters in (100, 500, 2000):
    n_evals = sum(1 for e in range(max_iters) if e % eval_iters == 0 and e != 0)
    print(f'eval_iters {eval_iters:>5}: {n_evals:>5} evaluations x {2*eval_iters:>5} forward passes = {n_evals*2*eval_iters:,}')
```

```text
eval_iters   100:  1499 evaluations x   200 forward passes = 299,800
eval_iters   500:   299 evaluations x  1000 forward passes = 299,000
eval_iters  2000:    74 evaluations x  4000 forward passes = 296,000
```

Because one number sets both the interval and the batch count, the total evaluation cost is about 2 x `max_iters` forward passes whatever value you pick. Changing `eval_iters` only trades fewer, smoother evaluations against more, noisier ones. Making evaluation cheaper would need two separate settings.

## Exercises

1. Late in a real run, the log shows `batch_loss` around 0.06. What is the actual cross-entropy loss of that micro-batch, and why is the logged number so small?
2. Why does `02_pre_training.py` save `training_state.pt` after the next optimizer update instead of right after the evaluation?
3. With `batch_size` 8, `block_size` 512 and `gradient_accumulation_steps` 32, how many optimizer updates does warmup last, and what learning rate does the very first update use?
4. On the DGX, `dtype` is bf16 and the GradScaler is disabled. In what situation would it turn on, and why must `scaler.unscale_(optimizer)` come before `clip_grad_norm_(..., max_norm=0.5)` in that case?
5. You resume a run and the validation loss at the next evaluation differs in the fourth decimal from what an uninterrupted run of the same config printed at the same micro-batch. Is resume broken? What would a difference in the second decimal suggest?

<details><summary>Answer</summary>

1. About 0.06 x 32 ≈ 1.9. The loop logs `batch_loss` after `loss = loss / gradient_accumulation_steps`, so the logged value is the real loss divided by 32. Multiply by 32 before comparing it with `train_loss` and `val_loss`, which are not divided. (In the tiny run, the first logged `batch_loss` was 2.75 with accumulation 4: a real loss of 11.0.)
2. At the evaluation, the current accumulation window is partly done: some micro-batches have added gradients into `.grad`, which is not part of any `state_dict`. Saving then would lose those gradients, and the resumed run would restart in the middle of a window. After the update the gradients are zero and the next micro-batch starts a fresh window, so the saved state is complete.
3. `ceil(1000 / 32)` = 32 updates. `LinearLR` starts at one third of the peak, so the first update uses 1e-4 / 3 ≈ 3.33e-5 (the `update 0` row of the schedule table).
4. On a CUDA GPU without bf16 support, `select_device_and_dtype` falls back to float16, `Runtime.resolve(..., allow_float16=True)` keeps it for pre-training, and the scaler is enabled (`runtime.uses_grad_scaler`). The gradients in `.grad` are then multiplied by the scale factor. `scaler.unscale_(optimizer)` divides them back first, so `clip_grad_norm_` measures and clips the real gradients and 0.5 means what it says. Without it, the norm would be inflated by the scale factor and nearly every update would be clipped hard. On the DGX and on the Mac the scaler is off and `unscale_` does nothing.
5. No. Resume restores the weights, optimizer, schedule, scaler and random-number state, so the resumed run draws the same batches. A last-digit difference comes from GPU arithmetic that is not bit-for-bit repeatable (the tiny run showed 8.5601 against 8.5602). A clear difference in the second decimal would suggest the runs did not draw the same batches: for example a changed config, a state file from another run, or runs on different hardware.

</details>

## On this Mac / on the DGX

**This Mac (M4 Max, 64 GB).** The code runs on the Apple GPU (`mps`) with fp32 weights and bf16 autocast. Measured: 1,008 ms per 8 x 512 micro-batch, about 4,060 tokens/s, 12.7 GB of GPU memory. The full run would be 42.0 h of training plus 26.5 h of evaluation, 68.5 h in total. Nobody has run it here; the tiny run above is the only pre-training this chapter performed.

**The DGX GB10.** There the code takes the original CUDA path: `device` `cuda`, bf16 autocast, GradScaler disabled, fp32 master weights. Your DGX numbers will be faster than the Mac's; measure them with the timing snippet above before you start. Data preparation (Chapter 2) must have produced `data/processed_datasets/train.bin` and `validation.bin` on that machine, and `data/models/` should hold no old `training_state.pt`. Then start the run so it survives a closed SSH session:

```bash
cd gemma3-ppo-rlhf
nohup .venv/bin/python -u 02_pre_training.py > pretrain.log 2>&1 &
```

What to watch, from the log (`tqdm` writes carriage returns, so split them out first):

```bash
tr '\r' '\n' < pretrain.log | grep -o 'Epoch.*'
```

- **Loss.** It starts near 10.8-11.0 (random guessing). Expect a steep drop over the first several thousand micro-batches, then a long slow decline. The first evaluation falls inside warmup (micro-batch 500 is only about 15 updates), so do not judge the run by it. Train and validation loss should stay close: the run sees the data only 1.3 times, so overfitting is unlikely. For reference, the original run (block 128, bf16 weights, the rising learning rate) ended near 1.8 train and 2.0 validation, as recorded in [`results/README.md`](../results/README.md). Your run changes all three of those, so your numbers will differ; they are the ones that count.
- **Learning rate.** The printed rate (5 decimals) should climb to `0.00010` by about micro-batch 1,000, then fall slowly, reaching about `0.00001` at the end. A rate that rises after warmup means an old config.
- **grad_norm** (in W&B or the JSONL log). Expect larger values in the first stretch of training, then a settled range. Sustained values far above the 0.5 clip, or sudden spikes together with a jump in loss, are the signs of trouble.

To stop the run, kill the process (`kill <pid>`) or press Ctrl-C if it runs in the foreground; to resume, run the same command again and look for the `[resume] continuing at micro-batch N` line. A state is saved shortly after every evaluation, so a crash costs at most about 530 micro-batches (the 500 since the last evaluation plus up to 31 before the save). Do not change the config between a run and its resume. When the run completes, relaunching only prints `[resume] the run already finished all 150000 micro-batches; ...`, so an accidental restart costs nothing. `training_state.pt` is about three times the size of `best_model_params.pt` (weights plus Adam's two averages), so roughly 2 GB for the full model. When the run ends, `data/models/best_model_params.pt` is your pre-trained model; Chapter 4 loads it.

For W&B on the DGX, install it (`pip install wandb`, it is not in `requirements.txt`), run `wandb login` once, and the same command logs there instead of to `data/models/train_log.jsonl`.

## Recap

- One micro-batch is 8 x 512 tokens; one optimizer update is 32 micro-batches (131,072 tokens); the run is 150,000 micro-batches = 4,688 updates ≈ 614M tokens ≈ 1.3 passes over the data.
- Gradient accumulation divides each loss by 32 and lets `backward()` add the gradients, which is exactly one big batch; the logged `batch_loss` is divided by 32 too.
- Weights stay in fp32 and autocast does the matrix maths in bf16; bf16 master weights silently drop updates of 1e-4, which you saw both in a 4-weight snippet and in a real (tiny) run.
- The schedule warms up over 32 updates from a third of the peak to 1e-4, then cosine-decays to 1e-5; the original `min_lr` of 5e-4 made it rise fivefold instead.
- `eval_iters` sets both the evaluation interval and its batch count, so evaluation costs about 2 x `max_iters` forward passes whatever its value (26.5 of 68.5 h on this Mac).
- Resume saves after the next optimizer update, restores everything including the random-number state (so the same batches follow), and continues at `[resume] continuing at micro-batch N`; a finished run says so instead of re-training, and you delete `training_state.pt` to start over.

Next: [Chapter 4 — Generating stories](04-inference.md).
