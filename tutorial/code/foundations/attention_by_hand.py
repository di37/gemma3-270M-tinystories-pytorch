"""Self-attention computed step by step in NumPy on a four-token example (foundations chapter).

Four tokens ("the cat sat on") with 4-number vectors and three small 4 x 2 weight matrices, chosen so
every step can be checked with pencil and paper: queries, keys, values, scores, the 1/sqrt(d) scale,
the softmax, the causal mask and the output. Then the same numbers from the hand-built PyTorch
``attention`` (``handmade.py``) and from PyTorch's own ``scaled_dot_product_attention``, and a check
that changing the last token leaves the earlier outputs alone.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/attention_by_hand.py [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import pick_device, size_parser

import numpy as np
import torch
from handmade import attention, causal_mask

TOKENS = ["the", "cat", "sat", "on"]
X = np.array([[1, 0, 1, 0],          # the
              [0, 2, 0, 1],          # cat
              [1, 1, 0, 0],          # sat
              [0, 0, 1, 1]], dtype=np.float64)   # on
W_Q = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float64)
W_K = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float64)
W_V = np.array([[1, 0], [0, 1], [1, 1], [0, -1]], dtype=np.float64)


def np_softmax(scores: np.ndarray) -> np.ndarray:
    """Row-wise softmax in NumPy (``-inf`` gets weight 0).

    Args:
        scores: A 2-D array.

    Returns:
        Rows of non-negative weights that sum to 1.
    """
    exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def show(name: str, matrix: np.ndarray) -> None:
    """Prints a labelled matrix with one row per token.

    Args:
        name: The heading.
        matrix: Rows in token order.
    """
    print(f"{name}:")
    for token, row in zip(TOKENS, matrix, strict=True):
        print(f"  {token:>4}  " + "  ".join(f"{v:7.3f}" for v in row))


def by_hand() -> np.ndarray:
    """Runs and prints every step of causal self-attention in NumPy.

    Returns:
        The causal attention output, ``(4, 2)``.
    """
    q, k, v = X @ W_Q, X @ W_K, X @ W_V
    show("Q = X W_q", q)
    show("K = X W_k", k)
    show("V = X W_v", v)
    scores = q @ k.T
    show("scores = Q K^T (row = query, column = key)", scores)
    scaled = scores / np.sqrt(q.shape[1])
    show("scaled = scores / sqrt(2)", scaled)
    show("softmax without a mask (rows sum to 1)", np_softmax(scaled))
    masked = np.where(np.triu(np.ones((4, 4), dtype=bool), k=1), -np.inf, scaled)
    weights = np_softmax(masked)
    show("causal weights = softmax(scaled + mask)", weights)
    row = masked[2, :3]
    print(f"  row 'sat' by hand: exp({row[0]:.3f}), exp({row[1]:.3f}), exp({row[2]:.3f}) = "
          + ", ".join(f"{e:.3f}" for e in np.exp(row)) + f"; divided by their sum {np.exp(row).sum():.3f}")
    out = weights @ v
    show("output = weights @ V", out)
    return out


def check_with_torch(expected: np.ndarray, device: str) -> None:
    """Recomputes the output with ``handmade.attention`` and PyTorch's fused kernel, then probes causality.

    Args:
        expected: The NumPy output.
        device: Where the PyTorch tensors live.
    """
    x, w_q, w_k, w_v = (torch.tensor(a, dtype=torch.float32, device=device) for a in (X, W_Q, W_K, W_V))
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    ours, _ = attention(q, k, v, causal_mask(4, device=device))
    fused = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    print(f"\nhandmade.attention vs NumPy: max diff {np.abs(ours.cpu().numpy() - expected).max():.1e}")
    print(f"torch scaled_dot_product_attention vs NumPy: max diff {np.abs(fused.cpu().numpy() - expected).max():.1e}")
    edited = x.clone()
    edited[3] = torch.tensor([5.0, -3.0, 2.0, 7.0], device=device)      # change the last token only
    q2, k2, v2 = edited @ w_q, edited @ w_k, edited @ w_v
    changed, _ = attention(q2, k2, v2, causal_mask(4, device=device))
    moved = (changed - ours).abs().amax(dim=-1).cpu().tolist()
    print("change 'on' -> how much each output row moves:", ", ".join(f"{t} {m:.3f}" for t, m in zip(TOKENS, moved,
                                                                                                   strict=True)))


def main() -> None:
    """Prints the hand computation and the PyTorch checks."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    check_with_torch(by_hand(), pick_device(args.device))


if __name__ == "__main__":
    main()
