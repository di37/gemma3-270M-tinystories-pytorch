# Chapter 4 — Pre-training your model

> You will pre-train your own Gemma 3 model on TinyStories, understand every part of the training loop, compare three ways of storing weights in 16-bit floats, survive a crash with a resume, and know exactly what the full 270M run needs on an NVIDIA machine.

**Time:** ~60 min reading; ~10 min running with `SIZE=tiny`, about 40 min more with `SIZE=small` (the chain step).  **Needs:** Chapter 3 outputs (`data/processed_datasets/train.bin` and `validation.bin`).

## Why this matters

Pre-training is where the model learns English and what a TinyStories story looks like. Everything after it (generation, fine-tuning, the reward model, PPO, GRPO) only reshapes what pre-training learned, and every later chapter starts from the checkpoint you make here: `runs/tutorial/$SIZE/pretrain/best_model_params.pt`. It is also the most expensive step: the full 270M run is 150,000 micro-batches, about 68.5 hours on an Apple M4 Max, so you want to understand the loop before you spend days of GPU time on it.

Several fixes in [FIXES.md](../FIXES.md) live in this loop: float32 master weights (section 1), the learning-rate schedule (section 2), resume (section 6) and the order of un-scaling and clipping on the fp16 path (section 8). The first two are mistakes that do not crash: the run finishes, the loss goes down, and the model is quietly worse than it should be. This chapter shows each of them with an experiment you can run in seconds.

## The idea

A language model is trained to **predict the next token**. `MemmapBatcher` (Chapter 3) cuts random windows of `block_size` tokens; the target is the same window shifted by one. The model outputs a score (a **logit**) for every vocabulary token at every position, and the loss is the **cross-entropy** between those scores and the true next tokens. An untrained model spreads its guess evenly over 50,257 tokens, so its loss starts near ln 50257 = 10.82.

The loop repeats four things: draw a batch, compute the loss, backpropagate, update the weights. Around that core the repository adds five pieces, each with a reason:

- **Gradient accumulation** gives a large effective batch on a GPU that cannot hold it at once.
- **Gradient clipping** stops one bad batch from throwing the weights far away.
- **Mixed precision** runs the heavy matrix maths in 16-bit floats for speed, while keeping a 32-bit copy of the weights somewhere so small updates are not lost.
- **A learning-rate schedule** starts gently, trains at the peak rate, then slows down to settle.
- **Evaluation, best-model saving and resume** tell you how the run is going, keep the best weights, and let a run survive a crash.

**Figure:** One pass of the pre-training loop in `PreTrainer.train`, for every micro-batch

```mermaid
flowchart TD
    A["micro-batch number n"] --> B{"n is a multiple of eval_iters?"}
    B -- yes --> C["evaluate train and val loss, save best_model_params.pt if better, mark a save as pending"]
    B -- no --> D["get_batch, forward under autocast, loss divided by accumulation steps"]
    C --> D
    D --> E["backward: gradients add up in .grad"]
    E --> F{"last micro-batch of an accumulation window?"}
    F -- no --> A
    F -- yes --> G["unscale, clip to 0.5, optimizer step, zero the gradients, scheduler step"]
    G --> H{"save pending?"}
    H -- yes --> I["write training_state.pt"]
    H -- no --> A
    I --> A
```

One naming note before the code: the loop variable in [`training/pre_trainer.py`](../training/pre_trainer.py) is called `epoch` (the original code's name), but it counts **micro-batches**, not passes over the data. This chapter says "micro-batch".

## Code tour

### The size presets

Every command of the chain reads its settings from a **size preset**: a folder in [`config/sizes/`](../config/sizes/) with the same seven JSON files as `config/` (model, pre-training, SFT, reward model, PPO, GRPO, evaluation), each with a `_notes` key that explains its values. [`config/README.md`](../config/README.md) describes them; `tutorial/code/pretraining/presets.py` prints what matters for pre-training.

**Table:** The three shipped presets (parameters with GPT-2's 50,257-token vocabulary; memory is weights, gradients and AdamW states at 16 bytes per parameter, without activations)

| Preset | Model | Parameters | Micro-batch | Updates of | Micro-batches | Tokens | Learning rate | 16 B / parameter | Meant for |
|---|---|---|---|---|---|---|---|---|---|
| `tiny` | 2 layers, emb 64 | 6.5M | 4 x 128 | 4 micro-batches | 400 | 0.2M | 1e-3 → 1e-4 | 0.10 GB | the checker and CI: minutes, even on a CPU |
| `small` | 6 layers, emb 256 | 30.3M | 8 x 512 | 4 micro-batches | 5,000 | 20.5M | 1e-3 → 1e-4 | 0.48 GB | the tutorial's default: a laptop GPU |
| `full` | 18 layers, emb 640 (the "270M") | 164.7M | 8 x 512 | 32 micro-batches | 150,000 | 614.4M | 1e-4 → 1e-5 | 2.63 GB | a large NVIDIA GPU, for days |

`tiny` and `small` use 10x the full run's learning rates: small models trained for a short time tolerate, and need, larger steps. The model is 164.7M parameters, not 270M, because it uses GPT-2's vocabulary instead of Gemma's 262k tokens (Chapter 3).

**Making your own preset.** A preset is only a folder, so you make one by copying a folder and editing values. Two things must stay consistent: the output paths inside the stage configs (`log_path`, `out`) must point at `runs/tutorial/<your name>/`, and `layer_types` in `model_config.json` must have one entry per layer. [`tutorial/code/pretraining/new_preset.py`](code/pretraining/new_preset.py) does both for you and checks the result: it copies `--from`, rewrites the paths, applies your `--model` and `--training` changes (values are JSON), rebuilds `layer_types` in Gemma's five-sliding-then-one-global pattern when you change `n_layers`, then loads the training config and builds the model. Every `02`–`08` command in the tutorial takes the preset through `config/sizes/$SIZE/...` and `runs/tutorial/$SIZE/...`, and `SIZE` (like `--size` of the helper scripts and `rebuild.py`) accepts any folder in `config/sizes/` that holds the seven files, so `SIZE=<your name>` runs the whole chain on your preset. A name that matches no folder stops with a message that lists the presets found.

### `02_pre_training.py` and its flags

[`02_pre_training.py`](../02_pre_training.py) is a thin entry point. Without flags it behaves exactly as the original script (configs from `config/`, outputs in `data/models/`); the flags point it anywhere else:

```python
args = build_parser().parse_args(argv)
config = TrainingConfig.from_json(args.training_config)
runtime = Runtime.resolve(args.device, config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                          param_dtype=config.param_dtype, precision=config.precision)
PreTrainer.from_dirs(config, load_model_config(args.model_config), runtime,
                     out_dir=args.out_dir, data_dir=args.data_dir).train()
```

- `--training_config` and `--model_config`: the two JSON files (the chain passes `config/sizes/$SIZE/...`).
- `--out_dir`: where `best_model_params.pt`, `training_state.pt` and `train_log.jsonl` go (default `data/models`; the chain uses `runs/tutorial/$SIZE/pretrain`).
- `--data_dir`: where `train.bin` and `validation.bin` are read (default `data/processed_datasets`).
- `--device {auto,cuda,mps,cpu}`: `auto` picks CUDA, then the Apple GPU (`mps`), then the CPU. `Runtime.resolve` in [`core/runtime.py`](../core/runtime.py) then picks the autocast dtype: bf16 on a GPU that supports it, fp16 with a GradScaler on an older CUDA GPU, no autocast (plain fp32) on the CPU.

`TrainingConfig` in [`core/config.py`](../core/config.py) is a frozen dataclass that refuses unknown or missing keys with a clear message. Its keys: `learning_rate` (peak) and `min_lr` (end of the decay); `max_iters` (micro-batches in the run), `warmup_steps` and `eval_iters`, all counted in micro-batches; `batch_size` and `block_size` (one micro-batch is `batch_size` x `block_size` tokens); `gradient_accumulation_steps`; `device` and `dtype` (the CUDA defaults); `ptdtype` (the weights' dtype in the default precision, `float32`); `logger`; and `precision`.

### Model, optimizer and seeds

`PreTrainer.from_config` builds the model with fixed seeds and `PreTrainer.__init__` builds the optimizer. The constants at the top of [`training/pre_trainer.py`](../training/pre_trainer.py) hold the original values: `MODEL_INIT_SEED = 123`, `DATA_SEED = 42`, `ADAMW_BETAS = (0.9, 0.95)`, `WEIGHT_DECAY = 0.1`, `ADAMW_EPS = 1e-9`, `GRAD_CLIP = 0.5`.

```python
torch.manual_seed(MODEL_INIT_SEED)
model = Gemma3Model({**model_config, "dtype": runtime.param_dtype})  # FIX: float32 weights by default
torch.set_default_device(runtime.device)
torch.manual_seed(DATA_SEED)
...
adamw = functools.partial(torch.optim.AdamW, lr=config.learning_rate, betas=ADAMW_BETAS,
                          weight_decay=WEIGHT_DECAY, eps=ADAMW_EPS)
self.optimizer = runtime.build_optimizer(model.parameters(), adamw)
```

**AdamW** keeps two running averages per weight: the mean of recent gradients (decay `beta1` = 0.9) and the mean of their squares (`beta2` = 0.95). It moves each weight by roughly `lr` times "average gradient divided by its typical size", so every weight takes steps of about the same size, about `lr`, whatever its gradient scale. `beta2` = 0.95 (PyTorch's default is 0.999) makes the second average react faster, which is common in transformer pre-training. `weight_decay` = 0.1 shrinks every weight a little towards zero on each update; the "W" means the decay is applied to the weight directly rather than mixed into the gradient. `runtime.build_optimizer` returns the plain AdamW, except in the `bf16_master` precision mode, where it wraps it (below). Adam keeps two extra numbers per weight, so the optimizer state is twice the size of the model.

### The loop and gradient accumulation

The heart of `PreTrainer.train`, and the two methods it calls on every micro-batch and every update (logging set-up left out):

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
```

`.backward()` **adds** into each parameter's `.grad`; it does not overwrite. The loop relies on that: it calls `backward()` once per micro-batch and only steps and clears the gradients every `gradient_accumulation_steps` micro-batches. Each micro-batch's loss is divided by that number first, so the sum of the gradients equals the gradient of the **mean** loss over the whole window, exactly as if you had one big batch. In the full preset that is 32 micro-batches of 8 x 512 = 131,072 tokens per update; in `small`, 4 micro-batches = 16,384 tokens. Two consequences you will see in the logs: `batch_loss` is logged **after** the division (a logged 0.34 with 32 accumulation steps is a real loss of about 10.9), and when `max_iters` is not a multiple of the accumulation steps the last update uses fewer micro-batches.

### Clipping, and the update

```python
def _optimizer_update(self, epoch: int, run: RunLogger) -> None:
    self.scaler.unscale_(self.optimizer)  # FIX: clip the real gradients, not fp16-scaled ones (no-op for bf16)
    grad_norm = clip_grad_norm_(self.optimizer, self.model.parameters(), GRAD_CLIP)
    run.log({"grad_norm": grad_norm}, step=epoch)
    self.scaler.step(self.optimizer)
    self.scaler.update()
    self.optimizer.zero_grad(set_to_none=True)
    self.scheduler.step()  # FIX: once per optimizer update, not per micro-batch
    if self.save_pending:  # ADDED (resume): gradients are zero here, so the saved state is exact
        self._save_state(epoch)
        self.save_pending = False
```

**Clipping** treats all gradients as one long vector. If its length (the L2 norm) is above 0.5, every gradient is scaled down so the length is exactly 0.5; otherwise nothing changes. The direction of the update stays the same, only its size is capped. The logged `grad_norm` is the length **before** clipping. `clip_grad_norm_` comes from [`core/precision.py`](../core/precision.py): it clips the fp32 master gradients in `bf16_master` mode and is PyTorch's own `clip_grad_norm_` otherwise. The **GradScaler** is only switched on for fp16 autocast (an older CUDA GPU without bf16); then `unscale_` must come before the clip, or the clip would measure gradients multiplied by the scale factor (65,536 at the start). With bf16, on every machine of this tutorial, all four `scaler` calls pass straight through.

### Mixed precision: three ways to store the weights

A floating-point number has a sign bit, exponent bits (the range) and mantissa bits (the precision). `eps` is the gap between 1.0 and the next number a format can store:

```text
float32   sign+exp+mantissa=1 + 8 + 23  eps=1.19e-07  max=3.4e+38  smallest normal=1.18e-38
bfloat16  sign+exp+mantissa=1 + 8 + 7   eps=0.00781  max=3.39e+38  smallest normal=1.18e-38
float16   sign+exp+mantissa=1 + 5 + 10  eps=0.000977  max=6.55e+04  smallest normal=6.1e-05
1e-8 in fp16: 0.0  in bf16: 1.0011717677116394e-08
```

(This is `torch.finfo` for each dtype; the Run it section has the command.) **bf16** has fp32's range but only about 3 significant digits; **fp16** has more precision but a tiny range, so a gradient of 1e-8 becomes 0 and fp16 training needs loss scaling. 16-bit matrix maths is much faster on GPUs and 16-bit tensors take half the memory, but an AdamW update is about `lr` = 1e-4, and near 1.0 bf16 can only store steps of 0.0078: `1.0 + 1e-4` rounds straight back to `1.0`. Updating bf16 weights directly loses most updates. That was the original code's bug (FIXES.md section 1). There are two cures, and the `"precision"` key of `training_config.json` (and of every stage config) chooses between them:

**Table:** The three precision modes and their memory per parameter, without activations (from `BYTES_PER_PARAMETER` in `core/precision.py`)

| `"precision"` | Weights | Gradients | fp32 master copy | AdamW m, v | Bytes per parameter |
|---|---|---|---|---|---|
| `autocast` (default) | fp32 | fp32 | none (the weights are fp32) | fp32 | 4 + 4 + 4 + 4 = 16 |
| `bf16_master` | bf16 | bf16 | in the optimizer | fp32 | 2 + 2 + 4 + 4 + 4 = 16 |
| `bf16_pure` | bf16 | bf16 | none | bf16 | 2 + 2 + 2 + 2 = 8 |

- **`autocast`** (the default, the fix of FIXES.md section 1): the weights stay fp32, and `torch.autocast` (`Runtime.autocast()`) runs the matrix multiplications in bf16 on a GPU, casting the weights on the fly. Softmax, log-softmax and the loss stay fp32. On the CPU there is no autocast: everything is fp32.
- **`bf16_master`**: the mixed-precision recipe taught in Stanford CS336, *Language Modeling from Scratch*, which cites Micikevicius et al. 2017, *Mixed Precision Training*: bf16 for the weights, activations and gradients, fp32 for the optimizer states. The model is built in bf16, and [`core/master_weights.py`](../core/master_weights.py) (`MasterWeightOptimizer`) wraps AdamW around an fp32 **master copy** of every weight. The 2017 paper used fp16 and therefore also loss scaling; bf16's range makes that unnecessary. Each update:

```python
self._grads_to_masters()      # bf16 gradients -> fp32 master gradients (once per update)
self.inner.step()             # AdamW on the fp32 masters, fp32 m and v
for p, m in self._copies():
    p.copy_(m)                # round to nearest bf16
    m.grad = None             # the fp32 gradient copy only lives during the update
```

  A 1e-4 update is kept in the fp32 master; the bf16 weight moves once the accumulated change crosses half a bf16 step. The masters and AdamW states are part of `optimizer.state_dict()`, so `training_state.pt` holds them and a resume is exact. During an update the fp32 gradient copy adds 4 transient bytes per parameter.
- **`bf16_pure`**: bf16 weights updated directly by AdamW, whose states are then bf16 too. It is the original bug, kept only so you can see it. Do not train with it.

`autocast` and `bf16_master` cost the same 16 bytes per parameter. What `bf16_master` changes is where the 16-bit copy lives: the weights the forward pass reads, the gradients and the saved checkpoints (`best_model_params.pt`) are bf16, which halves the bytes moved per forward pass and, on several GPUs, the bytes exchanged per update. Every loader reads either kind of checkpoint (`load_state_dict` casts).

### The learning-rate schedule

[`training/lr_schedule.py`](../training/lr_schedule.py) (`build_lr_scheduler`) chains two PyTorch schedulers, `LinearLR` for warmup and `CosineAnnealingLR` down to `min_lr`, counted in optimizer **updates**:

```python
total_updates = math.ceil(max_iters / gradient_accumulation_steps)
warmup_updates = max(1, math.ceil(warmup_steps / gradient_accumulation_steps))
scheduler_warmup = LinearLR(optimizer, total_iters=warmup_updates)  # Implement linear warmup
scheduler_decay = CosineAnnealingLR(optimizer, T_max=max(1, total_updates - warmup_updates),
                                    eta_min=min_lr)
scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_updates])
```

**Warmup** raises the rate over the first updates, because Adam's running averages are unreliable until they have seen a few gradients; `LinearLR` starts at one third of the peak, not at zero. **Cosine decay** then lowers it along half a cosine wave, fastest in the middle and gently near the end, so the model settles. The function refuses a `min_lr` at or above `learning_rate`: the original config had `min_lr` 5e-4 with a peak of 1e-4, so its "decay" climbed to five times the peak.

### Evaluation and the best model

[`training/loss.py`](../training/loss.py) (`LossEstimator.estimate_loss`) puts the model in eval mode and, for each split, averages the loss of `eval_iters` fresh random batches. `PreTrainer._evaluate` calls it every `eval_iters` micro-batches, prints `Epoch N: train loss ..., val loss ...` and `The current learning rate: ...`, logs the values, and saves the weights to `best_model_params.pt` (a bare `state_dict`) whenever the validation loss is the lowest so far. Because `eval_iters` is both the interval **and** the batch count, each evaluation costs 2 x `eval_iters` forward passes, and the whole run about 2 x `max_iters` forward passes, whatever value you pick. The full run keeps this as in the original, by choice. The last evaluation comes before the last `eval_iters` micro-batches, so `best_model_params.pt` never includes them (the final `training_state.pt` does).

### Resume

[`training/checkpoint.py`](../training/checkpoint.py) owns `training_state.pt`: `save` writes the model, optimizer, scheduler and GradScaler state dicts, a small `TrainingState` (the last finished micro-batch, the best validation loss and both loss lists) and the random-number state of the CPU, CUDA and Apple GPU generators; `load` puts all of it back. The write goes through `atomic_torch_save` in [`core/io.py`](../core/io.py): a temporary file, then a rename, so a crash mid-save never destroys the last good file. The timing is the subtle part. An evaluation happens in the middle of an accumulation window, when some micro-batches have already added gradients into `.grad`, and no `state_dict` includes `.grad`. So the evaluation only sets `save_pending`, and the save happens right after the **next** optimizer update, when the gradients have just been zeroed. A restart continues at the saved micro-batch + 1, the first micro-batch of a fresh window, with the generators exactly as they were, so it draws the same batches an uninterrupted run would have. When the loop completes, `_finish` writes one last state at micro-batch `max_iters - 1`: running the script again then says the run is finished instead of training anything.

### Logging

[`core/run_logger.py`](../core/run_logger.py) (`RunLogger`, shared by every stage) takes the config's `"logger"`:

- `"auto"`: W&B if the `wandb` package is installed **and** you are logged in (`WANDB_API_KEY` or `~/.netrc`), otherwise `"local"`. It never stops at a login prompt, and the local file below is written either way.
- `"local"`: one JSON object per line in `<out_dir>/train_log.jsonl`: a `config` line, `batch_loss` per micro-batch, `grad_norm` per update, and the evaluation values. Infinite values are written as `null`, so every line is strict JSON; a resumed run appends.
- `"wandb"`: always W&B, plus the same local JSONL file.
- `"tensorboard"`: the same JSONL file **plus** TensorBoard event files in `<out_dir>/tensorboard/train_log/`, which `tensorboard --logdir` shows as curves.

## Run it

Every command runs from the repository root. Set the size preset and the device once:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** This chapter reads Chapter 3's token files. If you skipped Chapter 3, this creates them (it downloads TinyStories once; with the files present it only says so):

```bash
.venv/bin/python 01_data_preparation.py
```

The outputs below are from an Apple M4 Max (64 GB) with `DEVICE=auto`, so the GPU (`mps`), unless a line says otherwise. GPU numbers vary in the last digits from run to run; on the CPU a rerun gives the same numbers.

### The presets

```bash
.venv/bin/python tutorial/code/pretraining/presets.py
```

```text
preset   layers  emb   params  tok/mb   tok/upd    micro updates   tokens  of data  lr             16 B/param
full         18  640   164.7M   4,096   131,072  150,000   4,688   614.4M  129.62%  0.0001 -> 1e-05    2.63 GB
small         6  256    30.3M   4,096    16,384    5,000   1,250    20.5M    4.32%  0.001 -> 0.0001    0.48 GB
tiny          2   64     6.5M     512     2,048      400     100     0.2M    0.04%  0.001 -> 0.0001    0.10 GB
```

The full run sees 1.3 passes over `train.bin`; `small` sees 4% of it, which is enough for a 30M model to write recognisable stories (Chapter 5).

### Make your own preset

A 3-layer, 96-wide variant of `tiny`, trained for 200 micro-batches with an evaluation every 50. `rebuild.py --print` shows the command the chain would run for it, then `rebuild.py` runs it. The first line removes the example if you ran this block before, the last one removes it again (keep the presets you make for yourself):

```bash
rm -rf config/sizes/my-tiny runs/tutorial/my-tiny
.venv/bin/python tutorial/code/pretraining/new_preset.py --from tiny --name my-tiny --model emb_dim=96 hidden_dim=192 n_layers=3 --training max_iters=200 eval_iters=50
SIZE=my-tiny .venv/bin/python tutorial/code/rebuild.py --upto pretrain --print
SIZE=my-tiny .venv/bin/python tutorial/code/rebuild.py --upto pretrain --device "$DEVICE"
rm -r config/sizes/my-tiny runs/tutorial/my-tiny       # this example only
```

```text
[preset] wrote config/sizes/my-tiny/ (outputs go to runs/tutorial/my-tiny/)
[preset] model: 3 layers, emb 96, 9.86M parameters; training: 200 micro-batches of 4 x 128
.venv/bin/python 02_pre_training.py --training_config config/sizes/my-tiny/training_config.json --model_config config/sizes/my-tiny/model_config.json --out_dir runs/tutorial/my-tiny/pretrain
[rebuild] pretrain: .venv/bin/python 02_pre_training.py --training_config config/sizes/my-tiny/training_config.json --model_config config/sizes/my-tiny/model_config.json --out_dir runs/tutorial/my-tiny/pretrain
[logger] W&B not configured; logging to runs/tutorial/my-tiny/pretrain/train_log.jsonl
...
Epoch 50: train loss 10.3257, val loss 10.3277
The current learning rate: 0.00093
Epoch 100: train loss 9.4716, val loss 9.4972
The current learning rate: 0.00061
Epoch 150: train loss 9.0169, val loss 9.0088
The current learning rate: 0.00027
[rebuild] pretrain done in 19.8 s
```

The new `layer_types` is `["sliding_attention", "sliding_attention", "full_attention"]`. A key that is not in the file (a typo such as `emb_dimm=96`) stops the script with `[preset] model_config.json has no key(s) ['emb_dimm']` and leaves nothing behind. To use a preset of your own for the whole chain, keep its folder and `export SIZE=<name>` before you follow the chapters.

### Gradient accumulation is exact

One batch of 32 against four micro-batches of 8 with the loss divided by 4, on a tiny least-squares model:

```bash
.venv/bin/python tutorial/code/pretraining/grad_accum.py
```

```text
one batch of 32   : [2.5674452781677246, -0.10364261269569397, -3.635316848754883]
4 x 8, loss / 4   : [2.5674452781677246, -0.10364261269569397, -3.6353166103363037]
```

The two agree up to float32 rounding in the last digit.

### The bf16 rounding trap

The number formats, then ten AdamW steps at lr 1e-4 on four weights that start at 1.0, once in fp32 and once in bf16:

```bash
.venv/bin/python - <<'EOF'
import torch
for name, dt, bits in [("float32", torch.float32, "1 + 8 + 23"), ("bfloat16", torch.bfloat16, "1 + 8 + 7"), ("float16", torch.float16, "1 + 5 + 10")]:
    f = torch.finfo(dt)
    print(f"{name:9s} sign+exp+mantissa={bits:11s} eps={f.eps:.3g}  max={f.max:.3g}  smallest normal={f.tiny:.3g}")
print("1e-8 in fp16:", torch.tensor(1e-8, dtype=torch.float16).item(), " in bf16:", torch.tensor(1e-8, dtype=torch.bfloat16).item())
EOF
.venv/bin/python tutorial/code/pretraining/bf16_trap.py
```

```text
...
torch.float32   after 10 AdamW steps: [0.9999849200248718, 1.0000401735305786, 1.0004849433898926, 0.9996242523193359]
torch.bfloat16  after 10 AdamW steps: [1.0, 1.0, 1.0, 1.0]
gap between 1.0 and the next bf16 number: 0.0078125
gap between 1.0 and the next fp32 number: 1.1920928955078125e-07
1.0 + 1e-4 in bf16: 1.0
```

(The first four lines are the format table in the Code tour.) Ten updates, zero movement in bf16. In the real model the token embeddings start around ±1, so with bf16 weights they barely train.

### The three precision modes, measured

The same pre-training run in all three modes. On the `small` preset, 200 micro-batches each (the same seeds and settings as the first 200 micro-batches of the chain's run, all inside warmup, no evaluation), measured on an Apple M4 Max GPU, twice:

**Table:** Precision modes on the `small` preset, 200 micro-batches of 8 x 512 tokens, Apple M4 Max (mps); tokens per second from two runs on a GPU shared with other jobs

| `"precision"` | Tokens/s (run 1 / run 2) | Weights, grads, optimizer (peak live) | Loss, last 20 micro-batches | Embedding numbers changed | `training_state.pt` |
|---|---|---|---|---|---|
| `autocast` | 14,050 / 18,818 | 0.49 GB | 4.967 | 100.0% | 363 MB |
| `bf16_master` | 13,914 / 19,071 | 0.49 GB | 4.972 | 77.1% | 424 MB |
| `bf16_pure` | 14,170 / 19,205 | 0.25 GB | 5.004 | 1.8% | 182 MB |

Read it column by column. **Speed** is the same in all three: on this GPU the matrix maths is bf16 under autocast anyway, and the two runs differ more from each other (the GPU was shared) than the modes do. **Memory** follows the table above: 30.3M parameters x 16 bytes = 0.48 GB for `autocast` and `bf16_master`, x 8 = 0.24 GB for `bf16_pure` (the measured peaks include a little more); the activations, not the parameters, dominate the GPU's total use (5.0–5.1 GB in all three). **Learning**: after 200 micro-batches the loss is almost the same, but `bf16_pure` already trails, and the embedding table shows why: in `bf16_pure` only 1.8% of its numbers ever moved, while the master copy of `bf16_master` collects the small updates until they cross a bf16 step (77% have, so far) and `autocast` moves every number on every update. **The state file** is 12 bytes per parameter for `autocast` (weights, m, v), 14 for `bf16_master` (bf16 weights, fp32 masters, m, v) and 6 for `bf16_pure`.

Now reproduce the comparison yourself, quickly, on `tiny` (it always uses `tiny`; pass `--size small` to repeat the measurement above). The script runs `02_pre_training.py` three times with only `"precision"` changed, from scratch, in `runs/tutorial/tiny/precision/<mode>/`, then measures each run the same way: the validation loss of the final weights in float32 on 20 seeded batches, the share of embedding numbers that changed, and the memory per parameter after one real update:

```bash
.venv/bin/python tutorial/code/pretraining/precision_compare.py --size tiny --device "$DEVICE"
```

```text
[demo] autocast: 02_pre_training.py --training_config runs/tutorial/tiny/precision/autocast/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/precision/autocast
[demo] bf16_master: 02_pre_training.py --training_config runs/tutorial/tiny/precision/bf16_master/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/precision/bf16_master
[demo] bf16_pure: 02_pre_training.py --training_config runs/tutorial/tiny/precision/bf16_pure/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/precision/bf16_pure
[demo] size tiny, 200 micro-batches per run on mps, validation loss in float32
precision     wall s  loss last 20  val loss  emb changed  bytes/param  state MB
autocast        41.1        9.7568    9.7565      100.0%         16.0      78.1
bf16_master     43.2        9.7519    9.7508       54.4%         16.0      91.1
bf16_pure       52.1        9.7893    9.8006        0.9%          8.0      39.1
```

The same picture at a smaller scale: 16, 16 and 8 bytes per parameter, measured on real tensors; `bf16_master` learns as well as `autocast` (here marginally better, which is noise at this size); `bf16_pure` has moved less than 1% of its embedding and trails in loss. On a CPU the script trains 20 micro-batches per mode instead of 200: PyTorch's bf16 matrix multiplications are far slower than fp32 ones on a CPU (one tiny micro-batch took 0.2 s in fp32 and 4.1 s in bf16 on the M4 Max's CPU), so the two bf16 runs take a few minutes there.

To train with a mode, set it in the training config (for example in a preset of your own): `"precision": "bf16_master"`.

### The learning-rate schedule

The shipped schedule of the full run against the original one, read at a few optimizer updates:

```bash
.venv/bin/python -W ignore tutorial/code/pretraining/lr_compare.py
```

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

The warmups match: both reach the peak after about 1,000 micro-batches (32 updates). After the peak, the original "decay" climbs to five times the peak because its `min_lr` was 5e-4; the shipped one falls from 1e-4 to 1e-5.

### What evaluation costs

```bash
.venv/bin/python tutorial/code/pretraining/eval_cost.py
```

```text
eval_iters   100:  1499 evaluations x   200 forward passes = 299,800
eval_iters   500:   299 evaluations x  1000 forward passes = 299,000
eval_iters  2000:    74 evaluations x  4000 forward passes = 296,000
```

For the full run that is about 299,000 evaluation forward passes against 150,000 training micro-batches; measured on the M4 Max, 26.5 of the 68.5 hours. Changing `eval_iters` alone only trades fewer, smoother evaluations for more, noisier ones. The `small` preset evaluates every 250 micro-batches: 19 evaluations of 500 forward passes.

### A crash and a resume

[`tutorial/code/pretraining/interrupt_and_resume.py`](code/pretraining/interrupt_and_resume.py) does what you would do at a terminal, but repeatably, always on the `tiny` preset: an uninterrupted reference run, then a run that gets Ctrl-C (SIGINT) once micro-batch 228 has been logged (just after the evaluation at 200), the same command again, and the same command a third time:

```bash
.venv/bin/python tutorial/code/pretraining/interrupt_and_resume.py --device "$DEVICE"
```

```text
[demo] the uninterrupted reference run first: 02_pre_training.py --training_config runs/tutorial/tiny/resume_demo_straight/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/resume_demo_straight
[demo] session 1: 02_pre_training.py --training_config runs/tutorial/tiny/resume_demo/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/resume_demo
[demo] sent Ctrl-C after micro-batch 228 was logged
   [logger] W&B not configured; logging to runs/tutorial/tiny/resume_demo/train_log.jsonl
   Traceback (most recent call last):
   KeyboardInterrupt
[demo] exit code -2; training_state.pt: saved epoch 203, best 9.018603324890137, scheduler last_epoch 51
[demo] session 2 (the same command again):
   [logger] W&B not configured; logging to runs/tutorial/tiny/resume_demo/train_log.jsonl
   [resume] continuing at micro-batch 204 (best val loss 9.0186)
micro-batch | uninterrupted val loss | resumed val loss
         40 |                10.7013 |          10.7013
         80 |                10.2851 |          10.2851
        120 |                 9.8212 |           9.8213
        160 |                 9.3947 |           9.3947
        200 |                 9.0185 |           9.0186
        240 |                 8.7537 |           8.7536
        280 |                 8.5602 |           8.5601
        320 |                 8.4308 |           8.4307
        360 |                 8.3394 |           8.3395
[demo] session 3 (the same command again):
   [logger] W&B not configured; logging to runs/tutorial/tiny/resume_demo/train_log.jsonl
   [resume] continuing at micro-batch 400 (best val loss 8.3395)
   [resume] the run already finished all 400 micro-batches; delete runs/tutorial/tiny/resume_demo/training_state.pt to start over
```

The evaluation at 200 set `save_pending`, and the next update finished at micro-batch 203 (`tiny` updates every 4 micro-batches), so that is what `training_state.pt` holds; the scheduler's `last_epoch` counts updates, 204 / 4 = 51. The second session repeats micro-batches 204 to 228 and loses nothing else. Its losses follow the uninterrupted run's to the fourth decimal, after the resume as before it: the restored random-number state made it draw the same batches. The last-digit differences, which appear even before the interrupt (9.8212 against 9.8213 at 120), come from the GPU: its bf16 arithmetic is not bit-for-bit repeatable. With `--device cpu` the two columns are identical. The third session restores the final state, finds nothing left to do and says so.

### Logging to TensorBoard

A short run of the preset with `"logger": "tensorboard"`, read back with TensorBoard's own reader:

```bash
.venv/bin/python tutorial/code/pretraining/tensorboard_demo.py --size "$SIZE" --device "$DEVICE"
```

```text
[demo] 02_pre_training.py --training_config runs/tutorial/tiny/tensorboard_demo/training_config.json --model_config config/sizes/tiny/model_config.json --out_dir runs/tutorial/tiny/tensorboard_demo
   [logger] logging to runs/tutorial/tiny/tensorboard_demo/train_log.jsonl; TensorBoard events in runs/tutorial/tiny/tensorboard_demo/tensorboard/train_log
   Epoch 20: train loss 10.8778, val loss 10.8625
   Epoch 40: train loss 10.7110, val loss 10.7130
   Epoch 60: train loss 10.5867, val loss 10.6118
[demo] runs/tutorial/tiny/tensorboard_demo/tensorboard/train_log: 1 event file(s)
   batch_loss                   80 points, last at step 79: 2.6350
   best_model_saved_at_epoch     3 points, last at step 60: 60.0000
   best_val_loss                 5 points, last at step 60: 10.6118
   epoch                         3 points, last at step 60: 60.0000
   grad_norm                    20 points, last at step 79: 0.4454
   learning_rate                 3 points, last at step 60: 0.0003
   train_loss                    3 points, last at step 60: 10.5867
   val_loss                      3 points, last at step 60: 10.6118
```

(This output is from `SIZE=tiny`.) One `batch_loss` point per micro-batch, one `grad_norm` per update (every 4 micro-batches) and one set of evaluation values every 20. To see the curves in a browser, start TensorBoard and open the address it prints (it runs until you press Ctrl-C):

<!-- skip-check: interactive server that runs until Ctrl-C -->
```bash
.venv/bin/tensorboard --logdir "runs/tutorial/$SIZE/tensorboard_demo/tensorboard"
```

To log a chain run to TensorBoard, set `"logger": "tensorboard"` in `config/sizes/$SIZE/training_config.json` (or in your own preset).

### The chain step: pre-train your model

This is the run every later chapter builds on. With `SIZE=small` it takes about 40 minutes on an Apple M4 Max GPU; with `SIZE=tiny`, about half a minute on a GPU and a few minutes on a CPU. If it stops for any reason, run the same command again: it resumes. If the run has already finished, it only says so.

```bash
.venv/bin/python 02_pre_training.py --training_config "config/sizes/$SIZE/training_config.json" --model_config "config/sizes/$SIZE/model_config.json" --out_dir "runs/tutorial/$SIZE/pretrain" --device "$DEVICE"
```

The `small` run below was made by `tutorial/code/rebuild.py --size small` (the same command) on an Apple M4 Max whose GPU other jobs were using at the same time; it took 2,454 s. These are lines of its own log, `runs/tutorial/small/pretrain/train_log.jsonl`:

```bash
head -2 "runs/tutorial/$SIZE/pretrain/train_log.jsonl"
grep '"val_loss"' "runs/tutorial/$SIZE/pretrain/train_log.jsonl" | tail -2
```

```text
{"config": {"learning_rate": 0.001, "max_iters": 5000, "warmup_steps": 200, "min_lr": 0.0001, "eval_iters": 250, "batch_size": 8, "block_size": 512}}
{"step": 0, "batch_loss": 2.751842498779297}
{"step": 4500, "epoch": 4500, "train_loss": 2.530701160430908, "val_loss": 2.5310046672821045, "learning_rate": 0.0001238814417272026, "best_val_loss": 2.5510077476501465}
{"step": 4750, "epoch": 4750, "train_loss": 2.5161187648773193, "val_loss": 2.5127146244049072, "learning_rate": 0.00010610683427057712, "best_val_loss": 2.5310046672821045}
```

The first `batch_loss` is 2.75 because it is divided by the 4 accumulation steps: a real loss of 11.0, just above ln 50257 = 10.82. `best_val_loss` in an evaluation line is the best **before** that evaluation.

**Table:** The `small` chain run's evaluations (from its `train_log.jsonl`; 8 x 512 tokens per micro-batch, 250 batches per split per evaluation)

| Micro-batch | Train loss | Validation loss | Learning rate |
|---|---|---|---|
| 250 | 4.4412 | 4.4221 | 1.00e-03 |
| 500 | 3.7159 | 3.7253 | 9.91e-04 |
| 1,000 | 3.2157 | 3.2120 | 9.40e-04 |
| 2,000 | 2.8245 | 2.8217 | 7.22e-04 |
| 3,000 | 2.6381 | 2.6683 | 4.34e-04 |
| 4,000 | 2.5547 | 2.5510 | 1.93e-04 |
| 4,750 | 2.5161 | 2.5127 | 1.06e-04 |

The loss falls fast for the first thousand micro-batches, then slowly; train and validation stay together because the run sees only 4% of the data once, so it cannot overfit. The best validation loss, 2.51 at micro-batch 4,750, is the one `best_model_params.pt` holds. The `grad_norm` in the same log starts at 0.69 and reaches 0.85 in the first updates (above the 0.5 clip, so those updates were clipped); from micro-batch 500 on it stays between 0.20 and 0.42 (median 0.32) and is never clipped again. The preset's notes measured about 20,500 tokens/s while training on an idle M4 Max, so the 5,000 training micro-batches alone take about 1,000 s; most of the rest of the 2,454 s went to the 19 evaluations (9,500 forward passes) and to sharing the GPU.

With `SIZE=tiny` the run is 400 micro-batches and ends near a validation loss of 8.3 (the resume demo above shows its curve): enough to test the chain, not to write stories.

### Evaluate your checkpoint

[`evaluate_checkpoint.py`](../evaluate_checkpoint.py) measures the loss and perplexity of any checkpoint on seeded random windows, with pre-training's own `LossEstimator`; perplexity is e to the loss, roughly "how many tokens the model hesitates between". Pass the preset's training config so the window size matches the run:

```bash
.venv/bin/python evaluate_checkpoint.py --checkpoint "runs/tutorial/$SIZE/pretrain/best_model_params.pt" --model_config "config/sizes/$SIZE/model_config.json" --training_config "config/sizes/$SIZE/training_config.json" --batches 50 --out "runs/tutorial/$SIZE/pretrain/eval_loss.json" --device "$DEVICE"
```

```text
[runtime] device=mps dtype=bfloat16 (weights float32)
[checkpoint] runs/tutorial/small/pretrain/best_model_params.pt: pre-trained weights (02), 30,260,736 parameters
[eval] 50 batches x 8 windows x 512 tokens per split, seed 2024
train loss 2.5015 | perplexity 12.20
val   loss 2.5382 | perplexity 12.66
[eval] wrote runs/tutorial/small/pretrain/eval_loss.json
```

(`SIZE=small`.) 50 batches is a smaller sample than the run's 250, so the numbers differ from the log's 2.51 in the second decimal; `--seed` fixes which windows are drawn. A validation perplexity of 12.7 means the 30M model is, on average, about as unsure as a choice among 13 equally likely tokens, against 50,257 before training.

## Experiments

1. **Learning rate and the bf16 trap.** Rerun the tiny comparison at the full run's learning rate, where every update is ten times smaller and rounds away even more often in `bf16_pure`. Copy `config/sizes/tiny` into a preset of your own with `new_preset.py --from tiny --name tiny-lr --training learning_rate=1e-4 min_lr=1e-5`, run `02_pre_training.py` on it once per mode (set `"precision"` in its training config), and compare the `Epoch` lines.
2. **Accumulation steps against batch size.** In your own preset, halve `batch_size` and double `gradient_accumulation_steps`. The tokens per update, the schedule and the loss curve should stay almost the same, while the activation memory per micro-batch halves.
3. **Where the time goes.** On your GPU, time the full model's micro-batches with `.venv/bin/python tutorial/code/pretraining/time_full.py --training_config config/sizes/full/training_config.json --model_config config/sizes/full/model_config.json --steps 20` (it needs about 13 GB of GPU memory) and multiply: 150,000 micro-batches of training plus about 299,000 evaluation forward passes at roughly a third of a micro-batch's cost each.

## Exercises

1. Late in the full run, the log shows `batch_loss` around 0.06. What is the real cross-entropy of that micro-batch?
2. Why does the loop save `training_state.pt` after the next optimizer update instead of right after the evaluation?
3. For the `small` preset (`warmup_steps` 200, `gradient_accumulation_steps` 4, `max_iters` 5,000), how many optimizer updates does warmup last, how many updates are there in total, and what learning rate does the very first update use?
4. `autocast` and `bf16_master` both cost 16 bytes per parameter. Why does `bf16_master` need a master copy at all, and why is its `training_state.pt` larger than `autocast`'s?
5. You resume a run on a GPU and the next validation loss differs in the fourth decimal from an uninterrupted run of the same config. Is resume broken? What would a difference in the second decimal suggest?
6. On an RTX 4090 with 24 GB, how much memory do the full model's weights, gradients and AdamW states take in each precision mode, and what else needs GPU memory?

<details><summary>Answer</summary>

1. About 0.06 x 32 ≈ 1.9. The loop logs `batch_loss` after dividing by `gradient_accumulation_steps` (32 in the full preset); `train_loss` and `val_loss` are not divided.
2. At the evaluation the current accumulation window is partly done: some micro-batches have added gradients into `.grad`, which no `state_dict` contains. Saving then would lose them, and the resumed run would restart in the middle of a window. Right after an update the gradients are zero and the next micro-batch starts a fresh window, so the saved state is complete.
3. `ceil(200 / 4)` = 50 warmup updates, `ceil(5000 / 4)` = 1,250 updates in total, and `LinearLR` starts at one third of the peak: 1e-3 / 3 ≈ 3.33e-4.
4. The weights it trains are bf16, which cannot store an update of about `lr` on a weight near 1.0; the fp32 master accumulates those updates until they are large enough to change the bf16 weight, which `bf16_pure` (no master) shows it needs. The state file holds bf16 weights (2 bytes), the fp32 masters (4) and AdamW's m and v (4 + 4): 14 bytes per parameter, against 12 for `autocast` (fp32 weights, m, v). Gradients are not saved in either.
5. No. Resume restores the weights, optimizer, schedule, scaler and random-number state, so the resumed run draws the same batches; a last-digit difference is GPU arithmetic that is not bit-for-bit repeatable (the demo shows it even before the interrupt). A difference in the second decimal would mean different batches or a different state: a changed config, a state file from another run, or another device.
6. 164,654,976 parameters x 16 bytes = 2.63 GB for `autocast` and `bf16_master` (plus 0.66 GB of transient fp32 gradients during each `bf16_master` update), x 8 = 1.32 GB for `bf16_pure`. On top come the activations saved for the backward pass, which depend on `batch_size` x `block_size`: the logits alone are 8 x 512 x 50,257 = 205.9M numbers, 0.41 GB in bf16 and 0.82 GB in fp32 (the loss computes them in fp32), plus their gradient, plus the attention and MLP activations of 18 layers, plus PyTorch's caching allocator. On the M4 Max the whole micro-batch used 12.7 GB of GPU memory; read your own number with `nvidia-smi`.

</details>

## Troubleshooting

- **`grep: runs/tutorial/.../train_log.jsonl: No such file or directory`** after a run. The run has not written its log yet (it stopped before the first line), or the path's `$SIZE` differs from the one you trained with. Every logger backend, W&B included, writes this file.
- **`[resume] the run already finished all N micro-batches`** when you wanted a new run. Delete `runs/tutorial/$SIZE/pretrain/training_state.pt` (or run `tutorial/code/rebuild.py --size "$SIZE" --upto pretrain --force`, which deletes the three files and trains again).
- **You changed the config and the resumed run behaves oddly.** Never change a config between a run and its resume: the saved optimizer, scheduler and position assume the old one. Delete the state file to start over.
- **`not a MasterWeightOptimizer state ... was the run saved with another precision than 'bf16_master'?`** The state file was written in another precision mode. Resume with the mode it was saved in, or start over.
- **`precision 'bf16_master' needs bfloat16, which this CUDA GPU does not support`.** Older NVIDIA GPUs have no bf16; use `"precision": "autocast"`, which falls back to fp16 with a GradScaler there.
- **Out of memory on a GPU.** Halve `batch_size` and double `gradient_accumulation_steps` in a preset of your own: same tokens per update, half the activations.
- **The run is far slower than the numbers here.** Check that the device is the GPU (`[runtime]` lines of the other scripts, `nvidia-smi`, Activity Monitor), and that no other job shares it; the `small` run here took 2,454 s on a shared GPU against about 30 minutes on an idle one.

## On your hardware

- **Mac (Apple GPU).** `auto` picks `mps`, with bf16 autocast over fp32 weights. Measured on an M4 Max (64 GB): the `small` chain run in 2,454 s on a shared GPU (about 20,500 tokens/s while training on an idle one, from the preset's notes); for the full model, 1,008 ms per 8 x 512 micro-batch (about 4,060 tokens/s) and 12.7 GB of GPU memory, so the full run would be 42.0 h of training plus 26.5 h of evaluation, 68.5 h. Nobody has run it here. The bf16 precision modes run at the same speed as `autocast` on this GPU. Avoid them on the CPU, where bf16 matrix maths is about 20x slower than fp32.
- **Linux, NVIDIA DGX GB10.** The CUDA path: `device` `cuda`, bf16 autocast, GradScaler off, fp32 weights by default. The GB10 has 128 GB of memory shared by CPU and GPU, so the full model (2.63 GB of parameter state plus the activations, 12.7 GB on the Mac) fits with room to spare; you could even raise `batch_size` in your own preset (and lower `gradient_accumulation_steps` to keep 131,072 tokens per update). This guide has no DGX timings; measure your own with `time_full.py` before you plan the run. The full run below.
- **Linux, NVIDIA RTX 4090.** The same CUDA path with bf16. 24 GB of GPU memory: the parameter state takes 2.63 GB (`autocast`), and the activations of an 8 x 512 micro-batch used 12.7 GB on the Mac, so the shipped settings should fit; check the real peak with `nvidia-smi` in the first minutes of the run. No 4090 timings are given here either: measure with `time_full.py`.

**The full 270M run (Linux, NVIDIA).** Make sure `data/processed_datasets/` holds the token files and `runs/tutorial/full/pretrain/` holds no old `training_state.pt` you do not want to resume. Measure first, then start the run with `nohup` so it survives a closed SSH session:

<!-- skip-check: needs an NVIDIA GPU with about 13 GB free -->
```bash
.venv/bin/python tutorial/code/pretraining/time_full.py --training_config config/sizes/full/training_config.json --model_config config/sizes/full/model_config.json --steps 20
```

<!-- skip-check: the full 270M run, days on one NVIDIA GPU -->
```bash
SIZE=full
mkdir -p runs/tutorial/full/pretrain
nohup .venv/bin/python -u 02_pre_training.py --training_config config/sizes/full/training_config.json --model_config config/sizes/full/model_config.json --out_dir runs/tutorial/full/pretrain --device cuda > runs/tutorial/full/pretrain/stdout.log 2>&1 &
```

What to watch (`tqdm` writes carriage returns, so split them first):

<!-- skip-check: needs the running full run and an NVIDIA GPU -->
```bash
tr '\r' '\n' < runs/tutorial/full/pretrain/stdout.log | grep -o 'Epoch.*' | tail -3
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

- **Loss.** It starts near 10.8–11.0 and falls steeply over the first several thousand micro-batches, then slowly. The first evaluation (micro-batch 500) is inside warmup, so do not judge the run by it. Train and validation stay close: 1.3 passes over the data are not enough to overfit.
- **Learning rate.** The printed rate climbs to `0.00010` by about micro-batch 1,000, then falls slowly to about `0.00001`. A rate that rises after warmup means an old config.
- **`grad_norm`** (in the log). Larger at the start, then a settled range; sustained values far above the 0.5 clip, or spikes together with a jump in loss, are the signs of trouble.
- **Files.** `best_model_params.pt` is 0.66 GB (fp32 weights) and `training_state.pt` about 2.0 GB (weights plus AdamW's m and v, 12 bytes per parameter). A state is saved shortly after every evaluation, so a crash costs at most about 530 micro-batches. To resume, run the same command again.

## Recap

- A preset is a folder of seven JSON files in `config/sizes/`; `tiny` (6.5M parameters, 400 micro-batches), `small` (30.3M, 5,000) and `full` (164.7M, 150,000) ship, and `new_preset.py` makes your own.
- `02_pre_training.py --training_config --model_config --out_dir --data_dir --device` runs `PreTrainer`: micro-batches whose loss is divided by the accumulation steps, then unscale, clip to 0.5, step, zero, and one scheduler step per update.
- `"precision"` chooses how weights are stored: `autocast` (fp32 weights, bf16 maths, 16 B per parameter), `bf16_master` (the recipe taught in Stanford CS336, citing Micikevicius et al. 2017: bf16 weights and gradients, fp32 masters and AdamW states, 16 B) and `bf16_pure` (8 B, loses updates); measured on the M4 Max, the speed is the same and only `bf16_pure` stops its embedding from learning.
- The schedule warms up from a third of the peak, then cosine-decays to `min_lr`, counted in updates; evaluation costs about 2 x `max_iters` forward passes whatever `eval_iters` is.
- Resume saves after the next update, restores everything including the random-number state, and reports a finished run instead of retraining; logs go to JSONL, W&B or TensorBoard.
- Your `small` model reached a validation loss of 2.51 (perplexity about 12.7) in 2,454 s on a shared M4 Max; the full run needs 2.63 GB of parameter state plus activations and is meant for an NVIDIA GPU.

Next: [Chapter 5 — Generating stories](05-generation.md).
