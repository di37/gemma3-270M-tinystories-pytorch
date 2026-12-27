"""Pre-trains a mixture-of-experts Gemma 3 with Chapter 4's data, schedule and loop (MoE chapter).

The model is the size preset's dense model with the feed-forward of every other block replaced by
``n_experts`` experts, ``top_k`` of which see each token (``moe.MoEGemma3Model``). Everything else is
Chapter 4's run: the same ``config/sizes/<size>/training_config.json`` (learning-rate schedule, batch,
evaluation cadence), the same training loop (``training.PreTrainer``) and the same seeds, so the MoE
model trains on exactly the batches the dense model saw, in the same order.

Two differences, both so that the comparison is fair and the run is short:

* ``--stop_at`` ends the run early (default: the whole tiny run, 1,000 of the small run's 5,000
  micro-batches). The learning-rate schedule is still the full run's, so at every step the learning
  rate equals the dense run's, and the losses can be compared step for step with Chapter 4's log.
* The reported train / validation losses are the cross-entropy only, as in the dense log; the router
  losses that are added to the training loss are logged separately.

Writes ``runs/tutorial/<size>/moe/<name>/``: ``train_log.jsonl`` (losses, router losses, expert load and
tokens/s at every evaluation), ``best_model_params.pt`` and ``summary.json``. A run whose
``summary.json`` exists is not repeated (``--force`` runs it again).

Run from the repository root::

    .venv/bin/python tutorial/code/moe/train_moe.py --name aux                       # aux_loss_coef 0.01
    .venv/bin/python tutorial/code/moe/train_moe.py --name no_aux --aux_loss_coef 0  # no load balancing
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, TOKEN_FILES, config_file, require, size_parser, stage_output

import argparse
import dataclasses
import json
import time

import torch
from tqdm.auto import tqdm

from core.config import TrainingConfig, load_model_config
from core.run_logger import RunLogger
from core.runtime import Runtime
from moe import MoEConfig, build_model, count_parameters
from moe_stats import CrossEntropyEstimator, LoadMeter
from training.batching import MemmapBatcher
from training.pre_trainer import DATA_SEED, MODEL_INIT_SEED, PreTrainer

STOP_AT = {"tiny": 400, "small": 1000}       # other presets: the whole run (training_config max_iters)


class MoEPreTrainer(PreTrainer):
    """Chapter 4's ``PreTrainer`` with an early stop, cross-entropy-only evaluation and router logging.

    Attributes:
        stop_at: Micro-batches to train (the schedule still spans ``config.max_iters``).
        meter: Collects the expert load and router losses of every MoE layer.
        clock: ``(time, micro-batch)`` where the current training stretch started (for tokens/s).
        records: One dict per evaluation, also written to the log.
    """

    def __init__(self, *args, stop_at: int, meter: LoadMeter, **kwargs) -> None:
        """Builds the trainer and swaps in the cross-entropy-only loss estimator.

        Args:
            *args: Passed on to ``PreTrainer``.
            stop_at: Micro-batches to train.
            meter: The router statistics collector (already attached to the model).
            **kwargs: Passed on to ``PreTrainer``.
        """
        super().__init__(*args, **kwargs)
        self.estimator = CrossEntropyEstimator(self.batcher, self.config.eval_iters, self.runtime)
        self.stop_at, self.meter = stop_at, meter
        self.clock = (time.perf_counter(), 0)
        self.records: list[dict] = []

    def train(self) -> None:
        """The ``PreTrainer`` loop, stopped after ``stop_at`` micro-batches, with a final evaluation."""
        with RunLogger(backend="local", config=self.config.logged_hyperparameters(), log_path=self.log_path) as run:
            self.model = self.model.to(self.runtime.device)
            self.clock = (time.perf_counter(), 0)
            for epoch in tqdm(range(self.stop_at), total=self.stop_at):
                if epoch % self.config.eval_iters == 0 and epoch != 0:
                    self._evaluate(epoch, run)
                self._micro_step(epoch, run)
                if self._is_update_step(epoch):
                    self._optimizer_update(epoch, run)
            self._evaluate(self.stop_at, run)

    def _evaluate(self, epoch: int, run: RunLogger) -> None:
        """Chapter 4's evaluation, then the training speed and the router statistics of the evaluation."""
        start, start_epoch = self.clock
        seconds = time.perf_counter() - start
        tokens = (epoch - start_epoch) * self.config.batch_size * self.config.block_size
        self.meter.reset()
        super()._evaluate(epoch, run)
        record = {"epoch": epoch, "train_loss": self.train_loss_list[-1], "val_loss": self.validation_loss_list[-1],
                  "train_tokens_per_s": tokens / seconds, **self.meter.summary()}
        run.log({k: v for k, v in record.items() if k != "epoch"}, step=epoch)
        self.records.append(record)
        self.clock = (time.perf_counter(), epoch)

    def _save_state(self, epoch: int) -> None:
        """No resumable state for this side branch (a finished run is skipped instead)."""


def build_parser() -> argparse.ArgumentParser:
    """The command line of the script.

    Returns:
        The parser.
    """
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--name", default=None, help="run folder under runs/tutorial/<size>/moe/ "
                                                     "(default: aux, or no_aux when --aux_loss_coef is 0)")
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--expert_hidden_dim", type=int, default=None,
                        help="hidden size of each expert (default: the dense hidden_dim // top_k)")
    parser.add_argument("--layers", default="every_other", help="all | every_other")
    parser.add_argument("--aux_loss_coef", type=float, default=0.01)
    parser.add_argument("--z_loss_coef", type=float, default=0.001)
    parser.add_argument("--stop_at", type=int, default=None, help="micro-batches to train (default: per size)")
    parser.add_argument("--force", action="store_true", help="train again even if summary.json exists")
    return parser


def moe_settings(args: argparse.Namespace, model_config: dict) -> MoEConfig:
    """The MoE settings the arguments ask for.

    Args:
        args: Parsed arguments.
        model_config: The dense model's shape.

    Returns:
        The MoE config.
    """
    hidden = args.expert_hidden_dim or model_config["hidden_dim"] // args.top_k
    return MoEConfig(n_experts=args.n_experts, top_k=args.top_k, expert_hidden_dim=hidden, layers=args.layers,
                     aux_loss_coef=args.aux_loss_coef, z_loss_coef=args.z_loss_coef)


def build_trainer(args: argparse.Namespace, out_dir: Path) -> tuple[MoEPreTrainer, MoEConfig, dict]:
    """Builds the MoE model with Chapter 4's seeds and wraps it in the trainer.

    Args:
        args: Parsed arguments.
        out_dir: The run folder.

    Returns:
        ``(trainer, MoE settings, run facts for summary.json)``.
    """
    config = TrainingConfig.from_json(config_file(args.size, "training_config"))
    runtime = Runtime.resolve(args.device, config_device=config.device, config_dtype=config.dtype,
                              allow_float16=True, param_dtype=config.param_dtype, precision=config.precision)
    model_config = load_model_config(config_file(args.size, "model_config"), dtype=runtime.param_dtype)
    moe = moe_settings(args, model_config)
    stop_at = args.stop_at or STOP_AT.get(args.size, config.max_iters)
    torch.manual_seed(MODEL_INIT_SEED)                     # as PreTrainer.from_config
    model = build_model(model_config, moe)
    params = count_parameters(model)
    torch.set_default_device(runtime.device)
    torch.manual_seed(DATA_SEED)                           # the same batches as the dense run
    batcher = MemmapBatcher(config.block_size, config.batch_size, runtime.device, runtime.device_type)
    trainer = MoEPreTrainer(model, config, runtime, best_model_path=str(out_dir / "best_model_params.pt"),
                            batcher=batcher, log_path=str(out_dir / "train_log.jsonl"), stop_at=stop_at,
                            meter=LoadMeter(model))
    facts = {"size": args.size, "device": runtime.device, "stop_at": stop_at, "schedule_max_iters": config.max_iters,
             "tokens": stop_at * config.batch_size * config.block_size,
             "total_params": params.total, "active_params": params.active}
    return trainer, moe, facts


def main() -> None:
    """Trains one MoE variant (or reports the finished one) and writes ``summary.json``."""
    args = build_parser().parse_args()
    for path in TOKEN_FILES:
        require(path)
    name = args.name or ("aux" if args.aux_loss_coef > 0 else "no_aux")
    out_dir = RUNS / args.size / "moe" / name
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not args.force:
        print(f"[moe] {summary_path} exists, skipped (--force trains again)")
        print(summary_path.read_text())
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer, moe, facts = build_trainer(args, out_dir)
    print(f"[moe] {name}: {dataclasses.asdict(moe)}")
    print(f"[moe] {facts['total_params']:,} parameters, {facts['active_params']:,} active per token; "
          f"{facts['stop_at']} of {facts['schedule_max_iters']} micro-batches on {facts['device']}")
    start = time.perf_counter()
    trainer.train()
    final = trainer.records[-1]
    summary = {"name": name, "moe": dataclasses.asdict(moe), **facts, "minutes": (time.perf_counter() - start) / 60,
               "dense_log": str(Path(stage_output(args.size, "pretrain")).parent / "train_log.jsonl"),
               "final": final, "evaluations": trainer.records}
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[moe] done in {summary['minutes']:.1f} min: val loss {final['val_loss']:.4f}, "
          f"load imbalance per layer {final['imbalance']}; wrote {summary_path}")


if __name__ == "__main__":
    main()
