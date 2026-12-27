"""What the vocabulary costs in parameters: the embedding table and the output head of each preset.

Tokenizers chapter. The model has an input embedding (``tok_emb``) and a separate, untied output head
(``out_head``), each ``vocab_size x emb_dim``. The script counts them for every preset in
``config/sizes/`` with GPT-2's 50,257 tokens, and again for a vocabulary of ``--vocab`` tokens (an 8k
BPE, say), building the models on PyTorch's ``meta`` device (shapes only, no memory).

Run from the repository root::

    .venv/bin/python tutorial/code/data/vocab_cost.py [--vocab 8192]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import argparse

import torch

from architecture import Gemma3Model, load_model_config

SIZES_DIR = Path("config/sizes")
VOCAB_TABLES = ("tok_emb.weight", "out_head.weight")


def counts(model_config: dict, vocab_size: int) -> tuple[int, int]:
    """Parameters in the two vocabulary tables, and in the whole model.

    Args:
        model_config: A preset's model shape.
        vocab_size: The vocabulary to build it with.

    Returns:
        ``(vocabulary-table parameters, all parameters)``.
    """
    with torch.device("meta"):
        model = Gemma3Model({**model_config, "vocab_size": vocab_size, "dtype": torch.float32})
    params = dict(model.named_parameters())
    return sum(params[name].numel() for name in VOCAB_TABLES), sum(p.numel() for p in params.values())


def main() -> None:
    """Prints one line per preset and vocabulary size."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vocab", type=int, default=8192, help="the smaller vocabulary to compare with")
    args = parser.parse_args()
    print(f"{'preset':<8}{'vocab':>8}{'emb + head':>12}{'all params':>12}{'share':>8}")
    for folder in sorted(SIZES_DIR.iterdir()):
        if not (folder / "model_config.json").exists():
            continue
        model_config = load_model_config(folder / "model_config.json")
        for vocab in (model_config["vocab_size"], args.vocab):
            table, total = counts(model_config, vocab)
            print(f"{folder.name:<8}{vocab:>8,}{table / 1e6:>11.1f}M{total / 1e6:>11.1f}M{table / total:>8.0%}")


if __name__ == "__main__":
    main()
