"""Why PPO computes log-probabilities in float32 (PPO chapter).

A ratio of 1.003 stored in bfloat16 becomes 1.0, and a log-softmax over 50,257 logits in bfloat16 is off
by up to several hundredths.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/bf16_ratio.py
"""

import torch
import torch.nn.functional as F


def main() -> None:
    """Prints the rounded ratio and the largest bf16 log-probability error."""
    print(torch.tensor(1.003).to(torch.bfloat16).item())      # a PPO ratio stored in bf16
    print(torch.tensor(1.003).item())                         # the same ratio in float32
    torch.manual_seed(0)
    logits = torch.randn(1, 50257) * 3
    lp32 = F.log_softmax(logits, dim=-1)
    lp16 = F.log_softmax(logits.bfloat16(), dim=-1).float()
    print("largest log-prob error in bf16:", (lp32 - lp16).abs().max().item())


if __name__ == "__main__":
    main()
