"""The Gemma 3 model and its config.

Exports:
    Gemma3Model: The language model (see ``architecture/gemma3.py``).
    load_model_config: Reads ``config/model_config.json`` into a new dict.
    MODEL_CONFIG_PATH: Default location of that file.

``from architecture import model_config`` still works for the inference notebook: the attribute is
read from the JSON file on first access (never at import time) and each access returns a fresh dict,
so changing it in one place cannot affect another.
"""

from architecture.gemma3 import Gemma3Model
from core.config import MODEL_CONFIG_PATH, load_model_config

__all__ = ["MODEL_CONFIG_PATH", "Gemma3Model", "load_model_config"]


def __getattr__(name: str) -> dict:
    """Lazily provides the legacy ``model_config`` attribute.

    Args:
        name: Attribute being looked up on the package.

    Returns:
        A new dict read from ``config/model_config.json`` when ``name == "model_config"``.

    Raises:
        AttributeError: For any other missing attribute.
    """
    if name == "model_config":
        return load_model_config()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
