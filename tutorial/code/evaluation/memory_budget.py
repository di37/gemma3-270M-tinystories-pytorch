"""Memory arithmetic of the chain for a size preset: weights, optimizer, the RL models, logits, KV cache.

Evaluation chapter, before the full 270M runs. Nothing is trained and no GPU is needed: the model is
built on PyTorch's ``meta`` device (shapes only, no memory) to count its parameters, and every other
number is multiplied out from the preset's configs:

* bytes per parameter for training in each ``"precision"`` mode (``core/precision.py``);
* the three models of a PPO / GRPO run (trained policy, frozen reference, frozen reward model);
* the logits of one RL forward pass, ``rows x tokens x 50,257`` (bf16 under autocast, then the float32
  copy and log-softmax that ``token_logprobs`` makes);
* the KV cache of one sampling batch (``block/kv_cache.py: kv_cache_bytes``), bf16.

The prompt lengths come from the preset's PPO prompt pool (the Instruct train file). Activations kept
for the backward pass are not included: they depend on the kernels, so measure them (``nvidia-smi``).
GB here means 10^9 bytes.

Run from the repository root::

    .venv/bin/python tutorial/code/evaluation/memory_budget.py [--size full]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, size_parser

import torch

from alignment.cli import parse_stage_args
from alignment.models.checkpoints import build_lm
from alignment.rl.setup import load_prompts
from block.kv_cache import kv_cache_bytes
from core.config import load_json_config, load_model_config
from core.precision import BYTES_PER_PARAMETER

GB = 1e9
BF16, FP32 = 2, 4


def count_parameters(model_config: dict) -> int:
    """Parameters of the language model, counted without allocating any weights.

    Args:
        model_config: Model shape.

    Returns:
        The number of parameters.
    """
    with torch.device("meta"):
        model = build_lm(model_config)
    return sum(p.numel() for p in model.parameters())


def rl_rows(stage: str, cfg: dict) -> int:
    """Responses sampled per RL step.

    Args:
        stage: ``"ppo"`` or ``"grpo"``.
        cfg: The stage config.

    Returns:
        ``batch_size`` (PPO) or ``prompts_per_step * group_size`` (GRPO).
    """
    return cfg["batch_size"] if stage == "ppo" else cfg["prompts_per_step"] * cfg["group_size"]


def print_training(params: int) -> None:
    """Prints weights + gradients + AdamW states per precision mode.

    Args:
        params: Parameter count.
    """
    for mode, parts in BYTES_PER_PARAMETER.items():
        detail = (f"weights {parts.weight}, grads {parts.grad}, master {parts.master}, "
                  f"AdamW {parts.adam_m}+{parts.adam_v}")
        print(f"  {mode:<12} {parts.total:>2} bytes/parameter -> {params * parts.total / GB:6.2f} GB ({detail})")


def print_rl(size: str, stage: str, params: int, model_config: dict) -> None:
    """Prints the models, logits and KV cache of one PPO or GRPO step.

    Args:
        size: The size preset.
        stage: ``"ppo"`` or ``"grpo"``.
        params: Parameter count of one language model.
        model_config: Model shape.
    """
    args = parse_stage_args(stage, "memory", ["--config", config_file(size, f"{stage}_config")])
    cfg = load_json_config(args.config)
    prompts = load_prompts(args, cfg, model_config["context_length"])
    rows, new = rl_rows(stage, cfg), cfg["max_new_tokens"]
    longest = max(len(p) for p in prompts)
    tokens = longest + new
    trained = params * BYTES_PER_PARAMETER["autocast"].total
    frozen = 2 * params * FP32                                    # reference + reward-model backbone
    logits = rows * tokens * model_config["vocab_size"] * (BF16 + FP32 + FP32)
    cache = kv_cache_bytes(model_config, rows, tokens, bytes_per_value=BF16)
    print(f"{stage.upper()}: {rows} responses per step, longest prompt {longest} + {new} new = {tokens} tokens")
    print(f"  policy (trained, autocast)    {trained / GB:6.2f} GB")
    print(f"  reference + reward model      {frozen / GB:6.2f} GB  (frozen, fp32 weights only)")
    print(f"  logits of one forward pass    {logits / GB:6.2f} GB  (bf16 + fp32 copy + fp32 log-softmax)")
    print(f"  KV cache while sampling       {cache['total'] / GB:6.3f} GB  (bf16; "
          f"{cache['all_global'] / GB:.3f} GB without the rolling buffer)")
    print(f"  sum                           {(trained + frozen + logits + cache['total']) / GB:6.2f} GB "
          "+ activations of the backward pass")


def main() -> None:
    """Prints the whole budget for one preset."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    model_config = load_model_config(config_file(args.size, "model_config"))
    params = count_parameters(model_config)
    print(f"[{args.size}] {params:,} parameters ({params * FP32 / GB:.2f} GB as fp32 weights)")
    print("Pre-training / SFT / reward model (weights + gradients + AdamW, without activations):")
    print_training(params)
    for stage in ("ppo", "grpo"):
        print_rl(args.size, stage, params, model_config)


if __name__ == "__main__":
    main()
