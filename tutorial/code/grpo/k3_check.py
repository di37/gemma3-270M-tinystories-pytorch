"""Do the k1 and k3 KL estimators average to the true KL? (GRPO chapter)

Draws tokens from a 3-token policy [0.5, 0.3, 0.2] with reference [0.4, 0.4, 0.2]: 8 samples (a small
batch) and a million. k1 can even get the sign wrong on 8 samples; k3 is never negative and closer.

Run from the repository root::

    .venv/bin/python tutorial/code/grpo/k3_check.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from alignment.rl.grpo import kl_k3


def main() -> None:
    """Prints the true KL and both estimates for 8 and 1,000,000 samples."""
    torch.manual_seed(0)
    pi = torch.tensor([0.5, 0.3, 0.2])           # policy
    ref = torch.tensor([0.4, 0.4, 0.2])          # reference
    print(f"true KL {(pi * (pi / ref).log()).sum():.4f}")
    x = torch.multinomial(pi, 8, replacement=True)            # 8 sampled tokens, as in a small batch
    k1 = pi.log()[x] - ref.log()[x]
    k3 = kl_k3(pi.log()[x], ref.log()[x])
    print(f"k1 per sample {[round(v, 3) for v in k1.tolist()]}  mean {k1.mean():.4f}")
    print(f"k3 per sample {[round(v, 3) for v in k3.tolist()]}  mean {k3.mean():.4f}")
    x = torch.multinomial(pi, 1_000_000, replacement=True)
    print(f"1M samples: k1 mean {(pi.log()[x] - ref.log()[x]).mean():.4f}  "
          f"k3 mean {kl_k3(pi.log()[x], ref.log()[x]).mean():.4f}")


if __name__ == "__main__":
    main()
