"""The Bradley-Terry and margin ranking losses for a few reward gaps (reward-model chapter).

P(chosen wins) = sigmoid(r_c - r_r) and the Bradley-Terry loss is -log sigmoid(r_c - r_r). The margin
ranking loss (``"loss": "margin"`` in the reward config) is max(0, margin - (r_c - r_r)). For each gap
the script prints both losses and their gradient with respect to r_c (computed by autograd), which is
what pushes the chosen score up during training. The last line shows that only the difference matters:
rewards 7 and 5 give the same loss as 2 and 0.

Run from the repository root::

    .venv/bin/python tutorial/code/reward_model/bradley_terry.py [--margin 1.0]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import argparse

import torch

from alignment.models.reward_model import DEFAULT_MARGIN, bradley_terry_loss, margin_ranking_loss

GAPS = (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0)


def loss_and_grad(loss_fn, gap: float) -> tuple[float, float]:
    """A pairwise loss at one gap and its gradient with respect to the chosen score.

    Args:
        loss_fn: ``f(r_chosen, r_rejected) -> scalar``.
        gap: ``r_c - r_r`` (the rejected score is 0).

    Returns:
        ``(loss, d loss / d r_c)``.
    """
    r_chosen = torch.tensor([gap], requires_grad=True)
    loss = loss_fn(r_chosen, torch.tensor([0.0]))
    loss.backward()
    return loss.item(), r_chosen.grad.item()


def main() -> None:
    """Prints the win probability, both losses and both gradients for each gap, then a shifted pair."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN, help="margin of the ranking loss")
    args = parser.parse_args()
    if args.margin < 0:
        raise SystemExit("--margin must not be negative")
    print(f"{'r_c - r_r':>9}  {'P(win)':>6}  {'BT loss':>7}  {'BT grad':>7}  {'margin loss':>11}  {'margin grad':>11}")
    for gap in GAPS:
        p = torch.sigmoid(torch.tensor(gap)).item()
        bt, bt_grad = loss_and_grad(bradley_terry_loss, gap)
        mr, mr_grad = loss_and_grad(lambda c, r: margin_ranking_loss(c, r, args.margin), gap)
        print(f"{gap:+9.1f}  {p:6.3f}  {bt:7.3f}  {bt_grad:+7.3f}  {mr:11.3f}  {mr_grad:+11.3f}")
    shifted = bradley_terry_loss(torch.tensor([7.0]), torch.tensor([5.0])).item()
    print(f"rewards 7 and 5 (gap +2.0): BT loss {shifted:.3f}")


if __name__ == "__main__":
    main()
