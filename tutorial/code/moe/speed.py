"""Training speed of the dense model and its MoE variant, on the same batches (MoE chapter).

Builds the size preset's dense ``Gemma3Model`` and the MoE variant ``train_moe.py`` trains (4 experts,
top-2, expert width ``hidden_dim // 2``, every other block), then times ``--steps`` training
micro-batches of each (forward, backward and an AdamW step, bf16 autocast on a GPU, the preset's
batch and block size) after ``--warmup`` untimed ones. Prints tokens per second and the ratio.

Run from the repository root::

    .venv/bin/python tutorial/code/moe/speed.py [--size small] [--device auto] [--steps 20]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TOKEN_FILES, config_file, require, size_parser, synchronize

import time

import torch

from core.config import TrainingConfig, load_model_config
from core.runtime import Runtime
from moe import MoEConfig, build_model
from training.batching import MemmapBatcher


def time_model(model: torch.nn.Module, batches: list, runtime: Runtime, warmup: int) -> float:
    """Seconds per micro-batch of training, averaged over the batches after the warm-up ones.

    Args:
        model: The model, on the device.
        batches: ``(x, y)`` pairs on the device.
        runtime: Supplies the autocast context.
        warmup: Batches run before the clock starts.

    Returns:
        Mean seconds per micro-batch.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for i, (x, y) in enumerate(batches):
        if i == warmup:
            synchronize(runtime.device)
            start = time.perf_counter()
        with runtime.autocast():
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    synchronize(runtime.device)
    return (time.perf_counter() - start) / (len(batches) - warmup)


def main() -> None:
    """Times both models and prints tokens per second."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    for path in TOKEN_FILES:
        require(path)
    config = TrainingConfig.from_json(config_file(args.size, "training_config"))
    runtime = Runtime.resolve(args.device, config_device=config.device, config_dtype=config.dtype,
                              allow_float16=True, param_dtype=config.param_dtype, precision=config.precision)
    model_config = load_model_config(config_file(args.size, "model_config"), dtype=runtime.param_dtype)
    moe = MoEConfig(n_experts=4, top_k=2, expert_hidden_dim=model_config["hidden_dim"] // 2,
                    aux_loss_coef=0.01, z_loss_coef=0.001)
    torch.manual_seed(0)
    batcher = MemmapBatcher(config.block_size, config.batch_size, runtime.device, runtime.device_type)
    batches = [batcher.get_batch("train") for _ in range(args.warmup + args.steps)]
    tokens = config.batch_size * config.block_size
    results = {}
    for name, settings in (("dense", None), ("moe 4x top-2", moe)):
        torch.manual_seed(123)
        model = build_model(model_config, settings).to(runtime.device).train()
        results[name] = time_model(model, batches, runtime, args.warmup)
        print(f"[{runtime.device}] {name:13s} {results[name] * 1000:7.1f} ms per micro-batch of {tokens} tokens "
              f"= {tokens / results[name]:8,.0f} tokens/s")
    print(f"[{runtime.device}] the MoE model trains at {results['dense'] / results['moe 4x top-2']:.2f}x "
          f"the dense model's speed")


if __name__ == "__main__":
    main()
