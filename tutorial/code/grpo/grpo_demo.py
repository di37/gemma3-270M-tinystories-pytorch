"""Group advantages, the k3 KL estimator and the per-response loss averaging of GRPO (GRPO chapter).

Two prompts with a group of 4 responses each; a group whose scores are all equal; k3 for four pairs of
log-probabilities; and the gradient of ``grpo_loss`` on a 3-token and a 1-token response, which shows
that every response counts equally regardless of its length.

Run from the repository root::

    .venv/bin/python tutorial/code/grpo/grpo_demo.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import tutorial_lib  # noqa: F401  (repository root on sys.path and as the working directory)

import torch

from alignment.rl.grpo import group_advantages, grpo_loss, kl_k3


def main() -> None:
    """Prints the advantages, k3 values and the loss gradient."""
    scores = torch.tensor([1.0, 2.0, 3.0, 6.0, -2.0, -1.9, -2.1, -2.0])   # rows 0-3 prompt A, 4-7 prompt B
    print("advantages", group_advantages(scores, group_size=4))
    print("same scores:", group_advantages(torch.tensor([5.0, 5.0, 5.0, 5.0]), group_size=4))
    for lp, ref in [(-1.0, -1.0), (-1.0, -1.1), (-1.0, -0.5), (-0.5, -2.0)]:
        k3 = kl_k3(torch.tensor(lp), torch.tensor(ref)).item()
        print(f"logp {lp:+.1f} ref {ref:+.1f}  log-ratio (logp-ref) {lp - ref:+.2f}  k3 {k3:.4f}")
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    loss, _ = grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor([1.0, -1.0]), mask,
                        clip_eps=0.2, kl_coef=0.05)
    loss.backward()
    print("loss", loss.item(), "grad", logp.grad)


if __name__ == "__main__":
    main()
