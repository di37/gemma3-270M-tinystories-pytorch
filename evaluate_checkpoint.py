"""Train / validation loss and perplexity of a pre-trained or SFT (or PPO / GRPO) checkpoint.

Draws ``--batches`` seeded random windows from ``data/processed_datasets/{train,validation}.bin`` with
pre-training's own ``LossEstimator``. ``--batch_size`` and ``--block_size`` default to
``config/training_config.json``, so the numbers are comparable with the pre-training log.

Usage:  python evaluate_checkpoint.py                                   (best_model_params.pt)
        python evaluate_checkpoint.py --checkpoint data/models/sft_model.pt --batches 200
        python evaluate_checkpoint.py --device cpu --batches 5 --out data/models/ppl.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from analysis.cli import checkpoint_parser, open_checkpoint
from analysis.perplexity import evaluate_loss
from core.config import TRAINING_CONFIG_PATH, TrainingConfig
from training.batching import PROCESSED_DIR


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line, filling batch and block size from the training config if not given.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed arguments, with ``batch_size`` and ``block_size`` set.
    """
    parser = checkpoint_parser(__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=100, help="random batches per split")
    parser.add_argument("--batch_size", type=int, default=None, help="default: the training config's")
    parser.add_argument("--block_size", type=int, default=None, help="default: the training config's")
    parser.add_argument("--training_config", default=TRAINING_CONFIG_PATH,
                        help="where the batch_size / block_size defaults come from")
    parser.add_argument("--data_dir", default=PROCESSED_DIR, help="directory with train.bin and validation.bin")
    parser.add_argument("--out", default=None, help="also write the results to this JSON file")
    args = parser.parse_args(argv)
    if args.batch_size is None or args.block_size is None:
        training = TrainingConfig.from_json(args.training_config)
        args = argparse.Namespace(**{**vars(args), "batch_size": args.batch_size or training.batch_size,
                                     "block_size": args.block_size or training.block_size})
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Loads the checkpoint, estimates the losses, prints them and optionally writes JSON.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Raises:
        SystemExit: On a missing checkpoint or token file, or out-of-range arguments.
    """
    args = parse_args(argv)
    loaded, runtime = open_checkpoint(args)
    print(f"[eval] {args.batches} batches x {args.batch_size} windows x {args.block_size} tokens per split, "
          f"seed {args.seed}", flush=True)
    report = evaluate_loss(loaded.model, runtime, args.batches, args.batch_size, args.block_size,
                           data_dir=args.data_dir, seed=args.seed)
    print("\n".join(report.lines()))
    if args.out:
        result = {"checkpoint": str(args.checkpoint), "kind": loaded.kind, "batches": args.batches,
                  "batch_size": args.batch_size, "block_size": args.block_size, "seed": args.seed,
                  **report.to_dict()}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
