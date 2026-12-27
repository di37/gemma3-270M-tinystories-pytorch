"""One PPO rollout's sampling with and without the KV cache, on your SFT model (PPO chapter).

Takes the first ``batch_size`` prompts of the preset's PPO prompt pool and samples a response to each from
``runs/tutorial/<size>/sft/sft_model.pt`` exactly as ``06_ppo.py`` does (``sample_batch``, the config's
temperature, top-k and ``max_new_tokens``), twice from the same seed: with ``use_kv_cache`` false (every
new token re-runs the whole sequence) and true (each new token runs once, Chapter 6). It prints the time,
the tokens per second and how many responses came out token-for-token identical. The first, untimed pass
warms the device up, so the first timed path is not charged for it.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/kv_rollout.py [--size small] [--device auto] [--repeats 3]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output, synchronize

import time

import torch

from alignment.cli import parse_stage_args
from alignment.models.checkpoints import frozen, load_lm
from alignment.rl.rollout import sample_batch, sampling_settings
from alignment.rl.setup import load_prompts
from core.config import load_json_config
from core.runtime import Runtime

SEED = 0


def timed_sample(model: torch.nn.Module, prompts: list[list[int]], sampling: dict, runtime: Runtime,
                 use_cache: bool) -> tuple[list[list[int]], float]:
    """Samples one response per prompt from ``SEED`` and times it.

    Args:
        model: The language model.
        prompts: Prompt token ids.
        sampling: ``sampling_settings`` of the PPO config.
        runtime: Device and autocast.
        use_cache: Sample with the KV cache.

    Returns:
        ``(responses, seconds)``.
    """
    torch.manual_seed(SEED)
    synchronize(runtime.device)
    start = time.perf_counter()
    _, responses, _ = sample_batch(model, prompts, {**sampling, "use_kv_cache": use_cache}, runtime.device,
                                   runtime.autocast())
    synchronize(runtime.device)
    return responses, time.perf_counter() - start


def main() -> None:
    """Samples the same batch both ways and prints the comparison."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per path (the best one is shown)")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    stage = parse_stage_args("ppo", "kv rollout", [
        "--config", config_file(args.size, "ppo_config"), "--model_config", config_file(args.size, "model_config")])
    cfg = load_json_config(stage.config)
    runtime = Runtime.resolve(pick_device(args.device))
    model, model_config, _ = load_lm(require(stage_output(args.size, "sft")))
    model = frozen(model).to(runtime.device)
    prompts = load_prompts(stage, {**cfg, "num_prompts": cfg["batch_size"]}, model_config["context_length"])
    sampling = sampling_settings(cfg)
    print(f"[kv_rollout] {len(prompts)} prompts, max_new_tokens {sampling['max_new_tokens']}, "
          f"device {runtime.device}")
    timed_sample(model, prompts, sampling, runtime, use_cache=True)            # warm-up, not shown
    results = {}
    for use_cache in (False, True):
        runs = [timed_sample(model, prompts, sampling, runtime, use_cache) for _ in range(args.repeats)]
        results[use_cache] = (runs[0][0], min(seconds for _, seconds in runs))
    for use_cache, (responses, seconds) in results.items():
        tokens = sum(len(r) for r in responses)
        print(f"use_kv_cache {str(use_cache).lower():5s}: {tokens:5d} tokens in {seconds:6.2f} s "
              f"= {tokens / seconds:7.0f} tokens/s")
    same = sum(a == b for a, b in zip(results[False][0], results[True][0], strict=True))
    print(f"speed-up {results[False][1] / results[True][1]:.1f}x; "
          f"{same}/{len(prompts)} responses identical with and without the cache")


if __name__ == "__main__":
    main()
