# Changes to the baseline

Everything the original pre-training code does is unchanged except the fixes below. The model architecture (`architecture/`, `block/`), the GPT-2 tokenizer, the untied embeddings, the manual attention, the configuration values other than `min_lr`, and the evaluation schedule are exactly as in the original repository. Each fix has a test in `tests/test_fixes.py` or `tests/test_resume.py`; run them with `.venv/bin/python -m pytest -q tests`.

## 1. Master weights in float32 (bf16 only for computation)

**Problem.** `02_pre_training.py` set `model_config["dtype"] = torch.bfloat16`, so every `nn.Embedding` and `nn.Linear` stored its weights in bfloat16, and AdamW updated them directly. bfloat16 keeps about 3 significant digits: near 1.0 the gap between neighbouring values is 0.0078, so an update of about 1e-4 rounds back to the same number. The token embeddings start near ±1 and barely trained; many output-layer updates rounded away too. The `autocast` context did not help, because it changes how operations compute, not how weights are stored.

**Fix.** Weights are built in float32, the dtype named by the `"ptdtype": "float32"` key that `config/training_config.json` already had but the code never read (`training/training_config.py: param_dtype`). The existing `ctx` autocast still runs the matrix multiplications in bfloat16, so speed is nearly the same.

**Test.** `test_fp32_master_weights_let_embeddings_learn` checks that a few AdamW steps at lr 1e-4 move every embedding row that was used.

## 2. Learning-rate schedule

**Problems.**
- `min_lr` was `5e-4`, above `learning_rate` (`1e-4`), so the cosine "decay" raised the learning rate fivefold over training.
- `scheduler.step()` ran on every micro-batch while the optimizer stepped once every 32 micro-batches.

**Fix.** `min_lr` is now `1e-5` (one tenth of the peak). The schedule is built by `training/lr_schedule.py: build_lr_scheduler` and stepped once per optimizer update. `warmup_steps` and `max_iters` keep their meaning in micro-batches (the training loop's unit) and are converted to updates, so the warmup length is the same as before: 1,000 micro-batches, or 32 updates. `build_lr_scheduler` refuses a `min_lr` at or above `learning_rate`.

**Tests.** `test_schedule_*` check the number of updates (4,688), the rise during warmup to exactly the peak, a decay that never rises again, the final value of `min_lr`, and the rejection of the old configuration.

## 3. End-of-text between stories

**Problem.** `data_processor/process.py` used `encode_ordinary`, which drops special tokens, and the stories were concatenated with nothing between them. The model never saw where a story ends and learned to run one story into the next.

**Fix.** `<|endoftext|>` (id 50256) is appended after every story. The prepared data now has exactly one per story (2,119,719 in `train.bin`, 21,990 in `validation.bin`). **Re-run `01_data_preparation.py`** if you have old `.bin` files: delete them first, because the script skips preparation when `train.bin` exists.

**Test.** `test_gpt2_processor_appends_end_of_text`.

## 4. Apple-silicon GPU

**Problem.** The device was `cuda` if available, otherwise `cpu`; on a Mac the code also fell back to float16 with no autocast.

**Fix.** `resolve_device_and_dtype` in `training/training_config.py` picks `cuda` (unchanged behaviour: bfloat16 if supported, else float16 with a GradScaler), then `mps` with bfloat16 autocast, then `cpu` in float32. On an NVIDIA machine such as the DGX GB10 nothing changes from the original CUDA path.

**Test.** `test_device_prefers_cuda_then_mps_then_cpu`.

## 5. Weights & Biases is optional

**Problem.** `wandb.login()` needs an account and stops at an interactive prompt without one, which also hangs background runs.

**Fix.** `training/run_logger.py: RunLogger` uses W&B when it is installed and you are logged in (`WANDB_API_KEY` or `~/.netrc`), and otherwise writes one JSON object per line to `data/models/train_log.jsonl`. The values logged are the same as before. Force a backend with `"logger": "wandb"` or `"local"` in `config/training_config.json`.

**Tests.** `test_local_logger_writes_jsonl`, `test_auto_backend_*`.

## 6. Resume

**Problem.** Only the best weights were saved, so an interrupted run had to start over.

**Fix.** After each evaluation, once the next optimizer update has finished (so no partially accumulated gradients are lost), `02_pre_training.py` saves model, optimizer, scheduler, GradScaler, position and loss history to `data/models/training_state.pt` (`training/checkpoint.py`, written to a temporary file and renamed so it is never half-written). The state also holds the random-number generators (CPU, CUDA, Apple GPU), so the batches after a resume are the ones an uninterrupted run would have drawn. Running the script again continues from there and prints `[resume] continuing at micro-batch N`. When the run finishes, a final state marks it complete, so running the script again prints that the run already finished instead of re-training the last stretch. To start over, delete `data/models/training_state.pt`. `best_model_params.pt` is saved exactly as before. Micro-batches between the last save and an interruption are trained (and logged) again after a resume; the local log writes `null` for infinite values such as the initial best validation loss, so every line is strict JSON.

**Tests.** `tests/test_resume.py` (state round trip, random-number state, atomic save, appending log, strict JSON). Also verified by killing a small run after micro-batch 360 and restarting it: it resumed at micro-batch 364 and finished; launching it again then reported the run as finished.

## 7. Context length 512 (was 128)

**Problem.** Pre-training used `block_size` 128, but a TinyStories story is about 224 GPT-2 tokens on average (474M tokens over 2.12M stories). The model rarely saw a whole story, never saw a beginning together with its ending, and never trained on a position beyond 127. The alignment stages then need up to about 640 positions (a 384-token prompt and story in SFT, plus up to 256 generated tokens in RLHF).

**Fix.** `block_size` 512 and `batch_size` 8 (was 32). Everything else stays the same: 8 x 512 x 32 = 131,072 tokens per optimizer update as before, 150,000 micro-batches, 4,688 updates, a 1,000-micro-batch warmup, about 614M tokens in total, and the same evaluation schedule.

**Cost.** Attention grows with the square of the context, so a micro-batch with the same number of tokens is a little slower: on an M4 Max, 4,060 tokens/s at block 512 against 4,800 at block 128.

## 8. Gradient clipping on the float16 path, and the GradScaler API

**Problem.** The loop called `clip_grad_norm_` before un-scaling the gradients. With float16 (a CUDA GPU without bfloat16 support) the GradScaler multiplies the loss by a large factor, so the clip measured scaled gradients and in practice never clipped. `torch.cuda.amp.GradScaler` is also deprecated and prints a warning.

**Fix.** `scaler.unscale_(optimizer)` right before clipping, and `torch.amp.GradScaler('cuda', ...)`. With bfloat16, as on the DGX GB10 and Apple GPUs, the scaler is disabled and both lines change nothing.

## 9. Inference notebook

**Problems.** `03_inference.ipynb` loaded `data/models/gpt2_tokenizer/best_model_params.pt`, but training saves `data/models/best_model_params.pt`; and it never moved the model or the prompts to the GPU.

**Fix.** Corrected path; device is cuda, then mps, then cpu; model and prompts are moved to it. Outputs in the notebook are unchanged from the original run.

## Not changed (on purpose)

- **Evaluation cost.** `eval_iters` (500) is both the evaluation interval and the number of batches per split, so every 500 micro-batches the run does 1,000 forward passes. Measured on an M4 Max at batch 8 x 512: 42.0 h of training plus 26.5 h of evaluation for the full run. Kept as in the original by choice. Note that changing `eval_iters` alone does not make evaluation cheaper: because one value sets both how often and how many batches, evaluation always costs about 2 x `max_iters` forward passes. Making it cheaper needs separate settings for the interval and the batch count.
- **requirements.txt** does not list `datasets`, `transformers` and `wandb`, which the code imports. Install them too: `pip install -r requirements.txt datasets transformers wandb`.

## Measured on this Mac (M4 Max, 64 GB)

Full configuration (164.7M parameters with the GPT-2 vocabulary), fp32 weights with bf16 autocast on the Apple GPU:

| Batch x context | Per micro-batch | Tokens/s | GPU memory | Full run (training + evaluation) |
|---|---|---|---|---|
| 32 x 128 (original) | 853 ms | ~4,800 | 11.8 GB | 35.6 h + 22.3 h = 58 h |
| 8 x 512 (now) | 1,008 ms | ~4,060 | 12.7 GB | 42.0 h + 26.5 h = 68.5 h |

The run is meant for an NVIDIA DGX GB10.
