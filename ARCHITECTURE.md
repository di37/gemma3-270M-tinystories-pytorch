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
tests/           unit tests and an end-to-end CPU run of 04-08
```

## Packages and their main classes

| Package | Module | Main classes / functions | Responsibility |
|---|---|---|---|
| `core` | `config.py` | `load_json_config`, `load_model_config`, `TrainingConfig` | Read `config/*.json` on demand (never at import time); drop `_notes`; validate the training config. |
| | `runtime.py` | `Runtime`, `select_device_and_dtype`, `seed_everything` | Device (CUDA, then Apple GPU, then CPU), autocast dtype, the `[runtime]` line. |
| | `run_logger.py` | `RunLogger`, `choose_backend` | W&B when logged in, otherwise `data/models/<stage>_log.jsonl`. |
| | `io.py` | `atomic_torch_save` | Write to a temporary file, then rename: no half-written checkpoints. |
| | `sampling.py` | `sample_next` | Temperature / top-k / greedy choice of the next token. |
| `block` | `attention.py`, `feedforward.py`, `rms_norm.py`, `transformer.py`, `rope.py` | `GroupedQueryAttention`, `FeedForward`, `RMSNorm`, `TransformerBlock`, `compute_rope_params`, `apply_rope` | One transformer layer and its parts. |
| `architecture` | `gemma3.py` | `Gemma3Model` (`hidden_states`, `logits`, `forward`, `generate`) | The language model. `forward = logits(hidden_states(x))` + loss; the reward model and the value head reuse `hidden_states`. |
| `data_processor` | `preparer.py` | `TinyStoriesPreparer` | Skip if both `.bin` files exist, else download, tokenize, write `data/processed_datasets/{train,validation}.bin`. |
| | `process.py` | `processor_gpt2_tokenizer`, `processor_gemma3_tokenizer` | `Dataset.map` tokenizers (GPT-2 appends `<|endoftext|>`). |
| `training` | `pre_trainer.py` | `PreTrainer` | The 02 loop: evaluation cadence, best-model save, gradient accumulation, unscale + clip, one scheduler step per update, resume, final-state marker. |
| | `batching.py` | `MemmapBatcher` (`get_batch`) | Random windows from the `.bin` files. |
| | `loss.py` | `LossEstimator` (`estimate_loss`) | Mean train / validation loss. |
| | `checkpoint.py` | `TrainingCheckpoint`, `TrainingState` | `data/models/training_state.pt` with RNG state. |
| | `lr_schedule.py` | `build_lr_scheduler` | Warmup + cosine, counted in optimizer updates (also used by SFT and the reward model). |
| `alignment` | `cli.py` | `parse_stage_args`, `load_stage`, `STAGE_ARGS` | Every flag of scripts 04-08, defined once. |
| `alignment.data` | `instruct.py`, `sft.py`, `preferences.py` | `load_records`, `format_prompt`, `encode_examples`, `collate_sft`, `sft_loss`, `build_pairs`, `collate_pairs` | TinyStories-Instruct parsing, the prompt template, SFT examples, preference pairs. |
| `alignment.models` | `reward_model.py`, `policy.py`, `heads.py`, `checkpoints.py` | `RewardModel`, `PolicyWithValue`, `scalar_head`, `load_lm`, `save_lm`, `load_reward_model` | Models built on `Gemma3Model` and their checkpoint files. |
| `alignment.rl` | `sampling.py`, `rollout.py`, `masked.py`, `ppo.py`, `grpo.py`, `setup.py` | `generate`, `sample_batch`, `pack`, `gae`, `ppo_update`, `grpo_update`, `RLModels`, `load_prompts` | Batched sampling, rollouts and the PPO / GRPO maths. |
| `alignment.trainers` | `base.py`, `sft.py`, `reward.py`, `ppo.py`, `grpo.py` | `BaseTrainer`, `SFTTrainer`, `RewardModelTrainer`, `PPOTrainer`, `GRPOTrainer` | One class per stage on a single shared base (config, runtime, seed, logger, step loop, optimizer helpers). |
| `alignment.evaluation` | `evaluator.py`, `metrics.py` | `Evaluator`, `summarize`, `word_coverage`, `distinct_n` | Script 08. |

## Entry points

| Script | Calls |
|---|---|
| `01_data_preparation.py` | `TinyStoriesPreparer().prepare()` |
| `02_pre_training.py` | `PreTrainer.from_config(TrainingConfig.from_json(), load_model_config(), Runtime.resolve(...)).train()` |
| `03_inference.ipynb` | `Gemma3Model`, `model.generate` (`from architecture import model_config` still works) |
| `04_sft.py` ... `07_grpo.py` | `<Stage>Trainer.from_args(parse_stage_args(...)).fit()` |
| `08_evaluate.py` | `Evaluator.from_args(parse_stage_args(...)).run()` |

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
