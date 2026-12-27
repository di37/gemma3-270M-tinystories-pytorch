"""How spread out is each policy's next-token distribution? Mean entropy on its own samples (PPO chapter).

RL fine-tuning tends to sharpen a policy (entropy collapse); the entropy bonus (``entropy_coef``) pushes
back. For every checkpoint this samples a response to the first ``--limit`` prompts of the preset's PPO
prompt pool (the PPO config's sampling settings, the same seed for every model) and reports the mean
entropy ``H = -sum_v pi(v) log pi(v)`` of the model's full next-token distribution over the response
positions: exactly the quantity the trainer logs as ``entropy``. ``ln(50257) = 10.82`` nats is the
entropy of a uniform guess over the GPT-2 vocabulary.

Default checkpoints: the chain's SFT, PPO and GRPO models that exist. Pass ``--checkpoint PATH``
(repeatable) to measure others, e.g. an experiment's ``ppo_policy.pt``.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/policy_entropy.py [--size small] [--device auto] [--limit 16]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import torch

from alignment.cli import parse_stage_args
from alignment.models.checkpoints import frozen, load_lm
from alignment.rl.entropy import masked_entropy
from alignment.rl.rollout import eos_rate, sample_batch, sampling_settings
from alignment.rl.setup import load_prompts
from core.config import load_json_config
from core.runtime import Runtime

SEED = 0


@torch.no_grad()
def measure(path: str, prompts: list[list[int]], sampling: dict, runtime: Runtime) -> dict[str, float]:
    """Samples from one checkpoint and measures the entropy of its own next-token distributions.

    Args:
        path: An SFT / PPO / GRPO checkpoint.
        prompts: Prompt token ids.
        sampling: ``sampling_settings`` of the PPO config.
        runtime: Device and autocast.

    Returns:
        ``{"entropy", "len", "eos"}``: mean entropy in nats over response positions, mean response
        length in tokens, share of responses that ended with end-of-text.
    """
    model = frozen(load_lm(require(path))[0]).to(runtime.device)
    torch.manual_seed(SEED)
    ctx = runtime.autocast()
    batch, responses, gen = sample_batch(model, prompts, sampling, runtime.device, ctx)
    with ctx:
        logits, _ = model(batch["input_ids"])
    return {"entropy": float(masked_entropy(logits, batch["action_mask"])), "len": gen["response_len"],
            "eos": eos_rate(responses)}


def main() -> None:
    """Measures every checkpoint and prints one row each."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=16, help="number of prompts")
    parser.add_argument("--checkpoint", action="append", help="checkpoint to measure (repeatable)")
    args = parser.parse_args()
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    paths = args.checkpoint or [stage_output(args.size, s) for s in ("sft", "ppo", "grpo")
                                if Path(stage_output(args.size, s)).exists()]
    stage = parse_stage_args("ppo", "policy entropy", [
        "--config", config_file(args.size, "ppo_config"), "--model_config", config_file(args.size, "model_config")])
    cfg = load_json_config(stage.config)
    runtime = Runtime.resolve(pick_device(args.device))
    context_length = load_lm(require(paths[0]))[1]["context_length"]
    prompts = load_prompts(stage, {**cfg, "num_prompts": args.limit}, context_length)
    sampling = {**sampling_settings(cfg), "use_kv_cache": True}     # same tokens, faster (Chapter 6)
    print(f"{'checkpoint':<50}{'entropy':>9}{'len':>8}{'eos':>7}")
    for path in paths:
        row = measure(path, prompts, sampling, runtime)
        print(f"{path:<50}{row['entropy']:>9.3f}{row['len']:>8.1f}{row['eos']:>7.2f}")


if __name__ == "__main__":
    main()
