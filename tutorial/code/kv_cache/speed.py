"""Generation speed with and without the KV cache, on the chain's pre-trained model (KV cache chapter).

Two measurements per device, each run once without and once with the cache:

* ``Gemma3Model.generate``: one prompt, ``--new_tokens`` greedy tokens (``temperature=0``), no early stop.
* ``alignment.rl.rollout.sample_batch``: the call a PPO / GRPO step makes, on a batch of 8 prompts of
  different lengths, with the sampling settings of ``config/sizes/<size>/ppo_config.json``
  (``max_new_tokens``, temperature, top-k) and its ``"use_kv_cache"`` switch set to false, then true;
  seeded, under the stage's autocast, each row stopping at end-of-text.

It prints the time, milliseconds per new token, the speed-up, and whether both paths produced the
same tokens. One warm-up run per path comes first (the Apple GPU prepares its kernels then).

Run from the repository root::

    .venv/bin/python tutorial/code/kv_cache/speed.py [--size small] [--devices cpu auto] [--new_tokens 256]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output, synchronize

import functools
import time
from collections.abc import Callable

import tiktoken
import torch

from alignment.models.checkpoints import load_pretrained
from alignment.rl.rollout import sample_batch, sampling_settings
from core.config import load_json_config
from core.runtime import Runtime

PROMPTS = ["Once upon a time", "Tom and his dog went to the park. The dog saw a big red ball and",
           "Lily liked to paint.", "One day, a little bird", "The sun was hot, so Ben and Mia went to the lake",
           "There was a big tree in the garden.", "Sam had a new toy car. He", "Mom said,"]


def timed(fn: Callable[[], object], device: str) -> tuple[object, float]:
    """Runs ``fn`` once and measures it, waiting for the GPU before and after.

    Args:
        fn: What to run.
        device: Where it runs.

    Returns:
        ``(its result, seconds)``.
    """
    synchronize(device)
    start = time.perf_counter()
    out = fn()
    synchronize(device)
    return out, time.perf_counter() - start


def compare(label: str, run: Callable[[bool], list], device: str) -> None:
    """Times ``run(use_cache)`` both ways and prints one line each plus the speed-up.

    Args:
        label: What is being timed.
        run: Generates with or without the cache and returns one list of new token ids per row.
        device: Where it runs.
    """
    results = {}
    for use_cache in (False, True):
        run(use_cache)                                                # warm-up
        results[use_cache] = timed(lambda use_cache=use_cache: run(use_cache), device)
    (plain, t_plain), (cached, t_cached) = results[False], results[True]
    tokens = sum(len(row) for row in plain)
    for name, seconds in (("no cache", t_plain), ("KV cache", t_cached)):
        print(f"[{device}] {label} {name}: {seconds:6.2f} s ({seconds / tokens * 1000:6.2f} ms per new token)")
    print(f"[{device}] {label} speed-up {t_plain / t_cached:.1f}x; same tokens: {plain == cached}")


def greedy_story(model: torch.nn.Module, context: torch.Tensor, new_tokens: int, use_cache: bool) -> list[list[int]]:
    """``Gemma3Model.generate`` with ``temperature=0`` and no early stop.

    Args:
        model: The model, on the device of ``context``.
        context: ``(1, T)`` prompt ids.
        new_tokens: Tokens to generate.
        use_cache: Decode with the KV cache.

    Returns:
        One list: the new token ids.
    """
    out = model.generate(context, new_tokens, temperature=0, use_cache=use_cache)
    return [out[0, context.size(1):].tolist()]


def ppo_rollout(model: torch.nn.Module, prompts: list[list[int]], ppo: dict, device: str,
                use_cache: bool) -> list[list[int]]:
    """One PPO rollout (``sample_batch``) with the config's sampling and ``use_kv_cache`` set as asked.

    Args:
        model: The model, on ``device``.
        prompts: Prompt token ids.
        ppo: The PPO stage config.
        device: Where the model runs.
        use_cache: The value of ``"use_kv_cache"``.

    Returns:
        The new token ids of every row.
    """
    torch.manual_seed(1234)
    sampling = sampling_settings({**ppo, "use_kv_cache": use_cache})
    return sample_batch(model, prompts, sampling, device, Runtime.resolve(device).autocast())[1]


def main() -> None:
    """Measures both generators on every requested device."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--devices", nargs="+", default=["cpu", "auto"], help="devices to measure")
    parser.add_argument("--new_tokens", type=int, default=256)
    args = parser.parse_args()
    model, _ = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    enc = tiktoken.get_encoding("gpt2")
    prompts = [enc.encode_ordinary(p) for p in PROMPTS]
    ppo = load_json_config(config_file(args.size, "ppo_config"))
    print(f"ppo_config.json sampling: {sampling_settings(ppo)}")
    for device in dict.fromkeys(pick_device(d) for d in args.devices):
        model = model.to(device).eval()
        context = torch.tensor([prompts[0]], device=device)
        compare(f"model.generate, 1 prompt, greedy, {args.new_tokens} tokens ",
                functools.partial(greedy_story, model, context, args.new_tokens), device)
        compare("PPO sample_batch, 8 prompts, ppo_config ", functools.partial(ppo_rollout, model, prompts, ppo, device),
                device)


if __name__ == "__main__":
    main()
