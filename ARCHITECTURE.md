# Code architecture

One package per concern, small modules, classes for things that hold state, plain functions for maths.
The numbered scripts at the repository root are thin entry points: they parse arguments and call one
class. Everything runs from the repository root (`python 0X_*.py`, the notebook, `pytest`).

```
core/            shared by every stage (no dependency on the other packages)
block/           transformer building blocks          (used by architecture/)
architecture/    the Gemma 3 model                    (uses block/, core/)
data_processor/  TinyStories -> token files           (01)
training/        pre-training                         (02; uses architecture/, core/)
alignment/       SFT, reward model, PPO, GRPO, eval   (04-08; uses architecture/, core/, training/)
scripts/         golden-master check for refactors
moe/             mixture-of-experts variant of the model (tutorial Chapter 7; uses architecture/, block/)
analysis/        checkpoint loading, sampling, perplexity, attention maps (sample.py, evaluate_checkpoint.py,
                 visualize_attention.py)
tests/           unit tests and an end-to-end CPU run of 04-08
tutorial/        the chapters; code/ holds their scripts and rebuild.py, check_tutorial.py runs them,
                 check_quotes.py checks that the code they quote still matches the code
book/            builds the tutorial into one Typst PDF
docs/            the Stanford CS336 coverage map
```

## Packages and their main classes

Each package below lists its modules, their main classes or functions, and what they are responsible for.

### `core`

- **`config.py`**: `load_json_config`, `load_model_config`, `TrainingConfig`. Read `config/*.json` on demand (never at import time); drop `_notes`; validate the training config.
- **`runtime.py`**: `Runtime`, `select_device_and_dtype`, `seed_everything`. Device (CUDA, then Apple GPU, then CPU), autocast dtype, weight dtype for the `precision` mode, `build_optimizer`, the `[runtime]` line.
- **`precision.py`**: `check_precision`, `precision_from_config`, `build_optimizer`, `clip_grad_norm_`, `BYTES_PER_PARAMETER`, `measured_bytes_per_parameter`. The `"precision"` key (`autocast` default, `bf16_master`, `bf16_pure`): validation, the optimizer and gradient clip of each mode, memory per parameter.
- **`master_weights.py`**: `MasterWeightOptimizer`. Mixed-precision recipe from Stanford CS336 (Micikevicius et al. 2017): wraps any torch optimizer; fp32 master copy of the bf16 weights, clip and step on the masters, round back into the weights; `state_dict` includes the masters so a resume is exact.
- **`run_logger.py`**: `RunLogger`, `choose_backend`. Always the local `data/models/<stage>_log.jsonl`; also W&B when logged in, or TensorBoard event files with `"logger": "tensorboard"`.
- **`io.py`**: `atomic_torch_save`. Write to a temporary file, then rename: no half-written checkpoints.
- **`sampling.py`**: `sample_next`, `top_p_filter`. Temperature / top-k / top-p (nucleus) / greedy choice of the next token.

### `block`

- **`attention.py`, `feedforward.py`, `rms_norm.py`, `transformer.py`, `rope.py`**: `GroupedQueryAttention`, `FeedForward`, `RMSNorm`, `TransformerBlock`, `compute_rope_params`, `apply_rope`. One transformer layer and its parts.
- **`kv_cache.py`**: `KVCache`, `RollingKVCache`, `ModelCache`, `new_model_cache`, `kv_cache_bytes`. Keys and values of earlier tokens for fast generation: a full cache for global layers, a rolling buffer of the window for sliding layers, optional attention-sink tokens; `Gemma3Model.new_cache` / `forward_step` use it, `generate(..., use_cache=True)` and the `use_kv_cache` config key switch it on.

### `architecture`

- **`gemma3.py`**: `Gemma3Model` (`hidden_states`, `logits`, `forward`, `forward_step`, `new_cache`, `generate`). The language model. `forward = logits(hidden_states(x))` + loss; the reward model and the value head reuse `hidden_states`.

### `data_processor`

- **`preparer.py`**: `TinyStoriesPreparer`. Skip if both `.bin` files exist, else download, tokenize, write `data/processed_datasets/{train,validation}.bin`.
- **`process.py`**: `processor_gpt2_tokenizer`, `processor_gemma3_tokenizer`. `Dataset.map` tokenizers (GPT-2 appends `<|endoftext|>`).
- **`byte_tokenizer.py`, `bpe.py`, `tokenizer_compare.py`**: `ByteTokenizer`, `BPETrainer`, `BPETokenizer`, `compare_tokenizers`. Tokenizers for comparison (bytes, a BPE trained on TinyStories via Hugging Face `tokenizers`, GPT-2); `python -m data_processor.tokenizer_compare` prints characters per token. The pipeline itself uses GPT-2.

### `training`

- **`pre_trainer.py`**: `PreTrainer`. The 02 loop: evaluation cadence, best-model save, gradient accumulation, unscale + clip, one scheduler step per update, resume, final-state marker.
- **`batching.py`**: `MemmapBatcher` (`get_batch`). Random windows from the `.bin` files.
- **`loss.py`**: `LossEstimator` (`estimate_loss`). Mean train / validation loss.
- **`checkpoint.py`**: `TrainingCheckpoint`, `TrainingState`. `data/models/training_state.pt` with RNG state.
- **`lr_schedule.py`**: `build_lr_scheduler`. Warmup + cosine, counted in optimizer updates (also used by SFT and the reward model).

### `alignment`

- **`cli.py`**: `parse_stage_args`, `load_stage`, `STAGE_ARGS`. Every flag of scripts 04-08, defined once.

### `alignment.data`

- **`instruct.py`, `sft.py`, `preferences.py`**: `load_records`, `format_prompt`, `encode_examples`, `collate_sft`, `sft_loss`, `build_pairs`, `collate_pairs`. TinyStories-Instruct parsing, the prompt template, SFT examples, preference pairs.

### `alignment.models`

- **`reward_model.py`, `policy.py`, `heads.py`, `checkpoints.py`**: `RewardModel`, `PolicyWithValue`, `scalar_head`, `load_lm`, `save_lm`, `load_reward_model`. Models built on `Gemma3Model` and their checkpoint files.

### `alignment.rl`

- **`sampling.py`, `rollout.py`, `masked.py`, `ppo.py`, `grpo.py`, `setup.py`, `entropy.py`**: `generate`, `sample_batch`, `pack`, `gae`, `ppo_update`, `grpo_update`, `RLModels`, `load_prompts`, `masked_entropy`. Batched sampling, rollouts and the PPO / GRPO maths.

### `alignment.trainers`

- **`base.py`, `sft.py`, `reward.py`, `ppo.py`, `grpo.py`**: `BaseTrainer`, `SFTTrainer`, `RewardModelTrainer`, `PPOTrainer`, `GRPOTrainer`. One class per stage on a single shared base (config, runtime, seed, logger, step loop, optimizer helpers).

### `alignment.evaluation`

- **`evaluator.py`, `metrics.py`**: `Evaluator`, `summarize`, `word_coverage`, `distinct_n`. Script 08.

### `moe`

- **`router.py`, `layer.py`, `block.py`, `model.py`, `losses.py`, `config.py`**: `TopKRouter`, `MoEFeedForward`, `MoETransformerBlock`, `MoEGemma3Model`, `build_model`, `count_parameters`, `load_balancing_loss`, `router_z_loss`. Mixture-of-experts variant of the model: top-k routing, load-balancing and z-loss, total vs active parameters (tutorial Chapter 7). Not used by scripts 01-08.

### `analysis`

- **`checkpoints.py`, `cli.py`, `generation.py`, `perplexity.py`, `attention.py`, `plots.py`**: `load_checkpoint`, `sample_completions`, `evaluate_loss`, `capture_attention`, `save_attention_figures`. Load any checkpoint of the pipeline; the code behind `sample.py`, `evaluate_checkpoint.py` and `visualize_attention.py`.

## Entry points

| Script | Calls |
|---|---|
| `01_data_preparation.py` | `TinyStoriesPreparer().prepare()` |
| `02_pre_training.py` | `PreTrainer.from_dirs(TrainingConfig.from_json(path), load_model_config(path), Runtime.resolve(...), out_dir, data_dir).train()` (flags default to the shipped paths) |
| `03_inference.ipynb` | `Gemma3Model`, `model.generate` (`from architecture import model_config` still works) |
| `04_sft.py` ... `07_grpo.py` | `<Stage>Trainer.from_args(parse_stage_args(...)).fit()` |
| `08_evaluate.py` | `Evaluator.from_args(parse_stage_args(...)).run()` |
| `sample.py` | `load_checkpoint`, `sample_completions` (temperature, top-k, top-p, instruction prompts) |
| `evaluate_checkpoint.py` | `load_checkpoint`, `evaluate_loss` (validation loss and perplexity) |
| `visualize_attention.py` | `capture_attention`, `save_attention_figures` (PNG heatmaps or TensorBoard) |

## The alignment step loop

`BaseTrainer.fit` evaluates the starting point (`before_training`), opens the `RunLogger`, runs
`train`, and saves (`after_training`). `train` is the same for every stage:

```
for step in 1..total_steps():
    metrics, progress = train_step(step, batch)     # stage-specific
    run.log(metrics, step)
    print "step i/n | progress"                     # every print_every steps and on step 1
    evaluate_during_training(step)                  # every cfg["eval_interval"] steps and at the end
    save_checkpoint(step)                           # every cfg["save_every"] steps and at the end
```

## Proving a refactor changed nothing

`scripts/golden_master.py` copies the code to a scratch directory and runs every stage on the CPU in
float32 with fixed seeds and a tiny model: model outputs, tokenizer ids, seeded batches, 01 on a
synthetic dataset, 02 (straight, re-run, crash and resume), and 04-08 end to end. It records logits,
losses, learning rates, logs, checkpoint hashes and printed lines; `--compare` lists every value that
differs between two recordings. Only the `Api` class in `scripts/golden_probes.py` knows how the code is
called.

```bash
python scripts/golden_master.py --out before.json --workdir /tmp/gm   # on the old code
python scripts/golden_master.py --out after.json  --workdir /tmp/gm   # on the new code
python scripts/golden_master.py --compare before.json after.json
```
