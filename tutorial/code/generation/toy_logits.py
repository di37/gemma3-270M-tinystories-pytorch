"""Temperature, top-k and top-p on five toy logits, and 1,000 draws with ``sample_next`` (generation chapter).

Run from the repository root::

    .venv/bin/python tutorial/code/generation/toy_logits.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from core.sampling import sample_next, top_p_filter

WORDS = ["dog", "cat", "ball", "tree", "moon"]
LOGITS = torch.tensor([[3.0, 2.5, 1.0, 0.5, -1.0]])   # the model's scores for the next word


def show(label: str, logits: torch.Tensor) -> None:
    """Prints the softmax probability of every word.

    Args:
        label: Row label.
        logits: ``(1, 5)`` scores.
    """
    p = torch.softmax(logits, dim=-1)[0]
    print(f"{label:20s}" + "  ".join(f"{w}={x:.3f}" for w, x in zip(WORDS, p.tolist(), strict=True)))


def main() -> None:
    """Prints three temperatures, top-k 2, two top-p values, the counts of 1,000 draws and the greedy choice."""
    for t in (0.5, 1.0, 2.0):
        show(f"temperature {t}", LOGITS / t)
    kth = torch.topk(LOGITS, 2).values[:, -1:]               # top-k = 2: keep the 2 best scores
    show("top-k 2, temp 1.0", LOGITS.masked_fill(LOGITS < kth, float("-inf")))
    for p in (0.8, 0.9):                                    # top-p: the smallest set reaching mass p
        show(f"top-p {p}, temp 1.0", top_p_filter(LOGITS, p))
    torch.manual_seed(0)
    draws = [WORDS[sample_next(LOGITS, temperature=1.0)[0]] for _ in range(1000)]
    print("1000 draws at temp 1.0:", {w: draws.count(w) for w in WORDS})
    print("temperature 0 (greedy):", WORDS[sample_next(LOGITS, temperature=0)[0]])


if __name__ == "__main__":
    main()
