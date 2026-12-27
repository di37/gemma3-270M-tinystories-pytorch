"""Shared plumbing used by both pre-training (``training/``) and alignment (``alignment/``).

Modules:
    config: JSON config loading (``load_json_config``, ``load_model_config``, ``TrainingConfig``).
    runtime: device and precision selection (``Runtime``) and ``seed_everything``.
    run_logger: ``RunLogger``, Weights & Biases when available, a local JSONL file otherwise.
    io: ``atomic_torch_save``, which never leaves a half-written checkpoint behind.
    sampling: ``sample_next``, temperature / top-k / top-p (nucleus) sampling of the next token.

Nothing here reads a file at import time; every config is loaded when a caller asks for it.
"""
