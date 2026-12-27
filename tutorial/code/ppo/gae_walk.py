"""The PPO chapter's worked GAE example: KL-shaped rewards, advantages, returns and whitening.

One sequence: one prompt position, then three response tokens; reward-model score 2.0, kl_coef 0.05,
gamma 1.0, lam 0.95. The numbers match the hand calculation in the chapter.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/gae_walk.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from alignment.rl.masked import masked_whiten
from alignment.rl.ppo import gae, kl_shaped_rewards


def main() -> None:
    """Prints the rewards, advantages, returns and whitened advantages."""
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    logp = torch.tensor([[0.0, -1.0, -2.0, -0.5]])       # policy log-probs of the sampled tokens
    ref = torch.tensor([[0.0, -1.2, -1.5, -0.5]])        # frozen SFT model's log-probs of the same tokens
    rewards = kl_shaped_rewards(torch.tensor([2.0]), logp, ref, mask, kl_coef=0.05)
    print("rewards   ", rewards)
    values = torch.tensor([[0.0, 0.5, 1.0, 1.5]])        # value head's guesses
    adv, ret = gae(rewards, values, mask, gamma=1.0, lam=0.95)
    print("advantages", adv)
    print("returns   ", ret)
    print("whitened  ", masked_whiten(adv, mask))


if __name__ == "__main__":
    main()
