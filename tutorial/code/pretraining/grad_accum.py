"""Gradient accumulation is exact: one batch of 32 against four micro-batches of 8 with the loss / 4.

Pre-training chapter, experiment 1. ``.backward()`` adds into ``.grad``, so dividing each micro-batch loss
by the number of micro-batches gives the gradient of the big batch (up to float32 rounding).

Run from the repository root::

    .venv/bin/python tutorial/code/pretraining/grad_accum.py
"""

import torch


def loss_fn(w: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    """Mean squared error of the linear model ``xb @ w``.

    Args:
        w: The weights, shape ``(3,)``.
        xb: Inputs, shape ``(n, 3)``.
        yb: Targets, shape ``(n,)``.

    Returns:
        The scalar loss.
    """
    return ((xb @ w - yb) ** 2).mean()


def main() -> None:
    """Prints both gradients of a tiny least-squares model."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(3))
    x, y = torch.randn(32, 3), torch.randn(32)
    loss_fn(w, x, y).backward()                   # one big batch of 32
    big = w.grad.clone()
    w.grad = None
    for xb, yb in zip(x.split(8), y.split(8), strict=True):   # 4 micro-batches of 8, loss / 4 each
        (loss_fn(w, xb, yb) / 4).backward()                      # .backward() ADDS into w.grad
    print("one batch of 32   :", big.tolist())
    print("4 x 8, loss / 4   :", w.grad.tolist())


if __name__ == "__main__":
    main()
