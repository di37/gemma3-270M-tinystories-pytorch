"""Stage 2: pre-train the Gemma 3 model from scratch on the TinyStories token files.

Reads ``config/training_config.json`` and ``config/model_config.json``; writes the best weights to
``data/models/best_model_params.pt``, the resumable state to ``data/models/training_state.pt`` and,
without a W&B login, the log to ``data/models/train_log.jsonl``. Running the script again resumes
from the saved state. The flags below change those paths and the device; without flags nothing changes.

Usage:  python 02_pre_training.py
        python 02_pre_training.py --training_config config/sizes/small/training_config.json \\
            --model_config config/sizes/small/model_config.json --out_dir runs/tutorial/small/pretrain
                                                           (the tutorial's model, see config/README.md)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from architecture import MODEL_CONFIG_PATH, load_model_config
from core.config import TRAINING_CONFIG_PATH, TrainingConfig
from core.runtime import DEVICE_CHOICES, Runtime
from training import PreTrainer
from training.batching import PROCESSED_DIR
from training.pre_trainer import MODELS_DIR


def build_parser() -> argparse.ArgumentParser:
    """The command line of the script; every default is the path the script has always used.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training_config", default=TRAINING_CONFIG_PATH, help="training hyper-parameters (JSON)")
    parser.add_argument("--model_config", default=MODEL_CONFIG_PATH, help="model shape (JSON)")
    parser.add_argument("--out_dir", default=MODELS_DIR,
                        help="where best_model_params.pt, training_state.pt and train_log.jsonl go")
    parser.add_argument("--data_dir", default=PROCESSED_DIR, help="where train.bin and validation.bin are read from")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: CUDA, then the Apple GPU, then the CPU (the config's device names the CUDA device)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Loads the configs, picks the device and runs (or resumes) pre-training.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    config = TrainingConfig.from_json(args.training_config)
    runtime = Runtime.resolve(args.device, config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                              param_dtype=config.param_dtype, precision=config.precision)
    PreTrainer.from_dirs(config, load_model_config(args.model_config), runtime,
                         out_dir=args.out_dir, data_dir=args.data_dir).train()


if __name__ == "__main__":
    main()
