"""The three precision modes side by side: the same short pre-training run in each (pre-training chapter).

For ``autocast``, ``bf16_master`` and ``bf16_pure`` it runs ``02_pre_training.py`` on a size preset with
only ``"precision"`` changed (and ``max_iters`` shortened, no evaluations during the run), each in its own
folder ``runs/tutorial/<size>/precision/<mode>/``, from scratch. Then it measures, the same way for all
three:

* the training loss of the last 20 micro-batches (from the run's ``train_log.jsonl``);
* the validation loss of the final weights (cast to float32, seeded batches, ``evaluate_loss``);
* the share of token-embedding numbers that changed from their initial values;
* the training memory per parameter (one real update on the CPU, ``measured_bytes_per_parameter``);
* the size of ``training_state.pt``, and the wall time of the run (including Python start-up).

``--max_iters`` defaults to 200 micro-batches on a GPU and 20 on the CPU: PyTorch's bfloat16 matrix
multiplications are much slower than float32 ones on a CPU (about 20x on an Apple M4 Max), so the two bf16
modes take about 4 s per tiny micro-batch there.

Run from the repository root (tiny: about a minute on a GPU, a few minutes on a CPU)::

    .venv/bin/python tutorial/code/pretraining/precision_compare.py [--size tiny] [--max_iters 200] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import TOKEN_FILES, config_file, pick_device, require, size_parser, stage_dir, write_config_copy

import functools
import json
import subprocess
import time
from dataclasses import dataclass

import torch

from analysis.perplexity import evaluate_loss
from architecture import Gemma3Model, load_model_config
from core.config import TrainingConfig
from core.precision import PRECISIONS, measured_bytes_per_parameter
from core.runtime import Runtime
from training.pre_trainer import MODEL_INIT_SEED

LAST_MICRO_BATCHES = 20
DEFAULT_ITERS = {"gpu": 200, "cpu": 20}       # bf16 matmuls are slow on a CPU
EVAL_SEED = 2024


@dataclass(frozen=True)
class ModeResult:
    """What one precision mode did.

    Attributes:
        mode: The ``"precision"`` value.
        seconds: Wall time of the ``02_pre_training.py`` process.
        last_loss: Mean training loss of the last ``LAST_MICRO_BATCHES`` micro-batches.
        val_loss: Validation loss of the final weights.
        emb_changed: Share of token-embedding numbers that differ from their initial values.
        bytes_per_param: Measured training memory per parameter (weights, gradients, optimizer, masters).
        state_mb: Size of ``training_state.pt`` in MB.
    """

    mode: str
    seconds: float
    last_loss: float
    val_loss: float
    emb_changed: float
    bytes_per_param: float
    state_mb: float


def run_mode(size: str, mode: str, max_iters: int, device_flags: list[str]) -> tuple[Path, float]:
    """Pre-trains from scratch with one precision mode.

    Args:
        size: The size preset.
        mode: One of ``PRECISIONS``.
        max_iters: Micro-batches to train (also the evaluation interval, so no evaluation runs).
        device_flags: ``[]`` or ``["--device", name]``.

    Returns:
        ``(output folder, wall time in seconds)``.
    """
    out = stage_dir(size, "precision") / mode
    for name in ("training_state.pt", "train_log.jsonl", "best_model_params.pt"):
        (out / name).unlink(missing_ok=True)
    config = write_config_copy(config_file(size, "training_config"), out / "training_config.json",
                               precision=mode, max_iters=max_iters, eval_iters=max_iters, logger="local")
    command = [sys.executable, "02_pre_training.py", "--training_config", str(config),
               "--model_config", config_file(size, "model_config"), "--out_dir", str(out), *device_flags]
    print(f"[demo] {mode}: " + " ".join(command[1:]), flush=True)
    start = time.perf_counter()
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    return out, time.perf_counter() - start


def last_losses(log_path: Path, accumulation: int) -> float:
    """Mean real loss of the last micro-batches (the log holds the loss divided by the accumulation).

    Args:
        log_path: The run's ``train_log.jsonl``.
        accumulation: ``gradient_accumulation_steps``.

    Returns:
        The mean loss.
    """
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    losses = [r["batch_loss"] * accumulation for r in records if "batch_loss" in r]
    return sum(losses[-LAST_MICRO_BATCHES:]) / len(losses[-LAST_MICRO_BATCHES:])


def embedding_change(model_config: dict, trained: torch.Tensor) -> float:
    """Share of token-embedding numbers that moved away from the run's initial weights.

    Args:
        model_config: The preset's model shape.
        trained: The trained ``tok_emb.weight`` (in the run's dtype).

    Returns:
        A fraction between 0 and 1.
    """
    torch.manual_seed(MODEL_INIT_SEED)     # the seed PreTrainer.from_config builds the model with
    initial = Gemma3Model({**model_config, "dtype": trained.dtype}).tok_emb.weight.detach()
    return (trained != initial).float().mean().item()


def bytes_per_parameter(model_config: dict, mode: str, autocast_dtype: torch.dtype) -> float:
    """Training memory per parameter after one real AdamW update on the CPU.

    Args:
        model_config: The preset's model shape.
        mode: One of ``PRECISIONS``.
        autocast_dtype: The weights' dtype in ``autocast`` mode (the config's ``ptdtype``).

    Returns:
        Bytes per parameter (weights, gradients, AdamW states, fp32 masters).
    """
    runtime = Runtime.resolve("cpu", param_dtype=autocast_dtype, precision=mode)
    model = Gemma3Model({**model_config, "dtype": runtime.param_dtype})
    optimizer = runtime.build_optimizer(model.parameters(), functools.partial(torch.optim.AdamW, lr=1e-3))
    ids = torch.randint(model_config["vocab_size"], (1, 17))
    with runtime.autocast():
        _, loss = model(ids[:, :-1], ids[:, 1:])
    loss.backward()
    optimizer.step()                       # the states now exist; the gradients are kept
    return measured_bytes_per_parameter(model.parameters(), optimizer)


def measure(size: str, mode: str, out: Path, seconds: float, device: str, eval_batches: int) -> ModeResult:
    """Collects every number of one finished run.

    Args:
        size: The size preset.
        mode: One of ``PRECISIONS``.
        out: The run's folder.
        seconds: Its wall time.
        device: Where to evaluate the validation loss.
        eval_batches: Seeded batches per split for the validation loss.

    Returns:
        The result row.
    """
    config = TrainingConfig.from_json(out / "training_config.json")
    model_config = load_model_config(config_file(size, "model_config"))
    weights = torch.load(out / "training_state.pt", map_location="cpu", weights_only=False)["model"]
    model = Gemma3Model({**model_config, "dtype": torch.float32})
    model.load_state_dict(weights)          # bf16 weights are cast to float32 exactly
    report = evaluate_loss(model.to(device), Runtime.resolve(device), eval_batches, config.batch_size,
                           config.block_size, seed=EVAL_SEED)
    torch.set_default_device("cpu")
    return ModeResult(mode=mode, seconds=seconds,
                      last_loss=last_losses(out / "train_log.jsonl", config.gradient_accumulation_steps),
                      val_loss=report.val_loss, emb_changed=embedding_change(model_config, weights["tok_emb.weight"]),
                      bytes_per_param=bytes_per_parameter(model_config, mode, config.param_dtype),
                      state_mb=(out / "training_state.pt").stat().st_size / 1e6)


def print_table(rows: list[ModeResult]) -> None:
    """Prints the comparison.

    Args:
        rows: One result per mode.
    """
    print(f"{'precision':<12} {'wall s':>7} {'loss last 20':>13} {'val loss':>9} {'emb changed':>12} "
          f"{'bytes/param':>12} {'state MB':>9}")
    for r in rows:
        print(f"{r.mode:<12} {r.seconds:>7.1f} {r.last_loss:>13.4f} {r.val_loss:>9.4f} {r.emb_changed:>11.1%} "
              f"{r.bytes_per_param:>12.1f} {r.state_mb:>9.1f}")


def main() -> None:
    """Runs the three modes, then measures and prints them."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--max_iters", type=int, default=None,
                        help="micro-batches per run (200 on a GPU, 20 on the CPU)")
    parser.add_argument("--eval_batches", type=int, default=20, help="seeded batches per split for the val loss")
    args = parser.parse_args()
    for path in TOKEN_FILES:
        require(path)
    device = pick_device(args.device)
    max_iters = args.max_iters or DEFAULT_ITERS["cpu" if device == "cpu" else "gpu"]
    if max_iters < LAST_MICRO_BATCHES:
        raise SystemExit(f"--max_iters must be at least {LAST_MICRO_BATCHES}")
    flags = [] if args.device == "auto" else ["--device", args.device]
    runs = [(mode, *run_mode(args.size, mode, max_iters, flags)) for mode in PRECISIONS]
    print(f"[demo] size {args.size}, {max_iters} micro-batches per run on {device}, validation loss in float32")
    print_table([measure(args.size, mode, out, seconds, device, args.eval_batches) for mode, out, seconds in runs])


if __name__ == "__main__":
    main()
