"""Stage 2: pre-train the Gemma 3 model from scratch on the TinyStories token files.

Reads ``config/training_config.json`` and ``config/model_config.json``; writes the best weights to
``data/models/best_model_params.pt``, the resumable state to ``data/models/training_state.pt`` and,
without a W&B login, the log to ``data/models/train_log.jsonl``. Running the script again resumes
from the saved state.

Usage:  python 02_pre_training.py
"""

from architecture import load_model_config
from core.config import TrainingConfig
from core.runtime import Runtime
from training import PreTrainer


def main() -> None:
    """Loads the configs, picks the device and runs (or resumes) pre-training."""
    config = TrainingConfig.from_json()
    runtime = Runtime.resolve(config_device=config.device, config_dtype=config.dtype, allow_float16=True,
                              param_dtype=config.param_dtype)
    PreTrainer.from_config(config, load_model_config(), runtime).train()


if __name__ == "__main__":
    main()
