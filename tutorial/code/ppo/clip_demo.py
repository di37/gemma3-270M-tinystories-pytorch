"""The clipped PPO losses on four hand-picked tokens (PPO chapter).

Policy loss for ratios 1.1 / 1.5 with advantage +1 and 0.9 / 0.5 with advantage -1 (``clip_eps`` 0.2):
which tokens are clipped and what the loss is; then the clipped value loss for an old value 0.0, a new
value 2.0 and a return 1.0.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/clip_demo.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from alignment.rl.ppo import ppo_policy_loss, ppo_value_loss


def main() -> None:
    """Prints the per-token and combined policy loss and the value loss."""
    ratio = torch.tensor([[1.1, 1.5, 0.9, 0.5]])          # new prob / old prob for four tokens
    adv = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    mask = torch.ones(1, 4)
    for i in range(4):
        loss, clipfrac = ppo_policy_loss(torch.log(ratio[:, i:i + 1]), torch.zeros(1, 1), adv[:, i:i + 1],
                                         mask[:, :1], clip_eps=0.2)
        print(f"ratio {ratio[0, i].item():.1f}  A {adv[0, i].item():+.0f}  ->  "
              f"loss {loss.item():+.2f}  clipped {clipfrac.item():.0f}")
    loss, clipfrac = ppo_policy_loss(torch.log(ratio), torch.zeros(1, 4), adv, mask, clip_eps=0.2)
    print(f"all four: loss {loss.item():+.3f}  clipfrac {clipfrac.item():.2f}")
    value_loss = ppo_value_loss(torch.tensor([[2.0]]), torch.tensor([[0.0]]), torch.tensor([[1.0]]),
                                torch.ones(1, 1), clip=0.2)
    print("value loss:", value_loss.item())


if __name__ == "__main__":
    main()
