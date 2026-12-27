"""One shared gradient clip against ``clip_grad_norms``' two separate clips (PPO chapter).

Builds exactly the loss ``ppo_update`` builds (``pg_loss + vf_coef * v_loss``) on a rollout of the chain's
models (``rollout_setup.py``, CPU), runs ``backward()``, then clips the same gradients two ways: one clip
over all of the policy's parameters (how the code worked before the fix) and ``clip_grad_norms``. With a
large score scale the shared clip shrinks the language model's gradient for no reason the policy caused.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/grad_clip_demo.py [--size small] [--scale 1] [--scale 20]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import size_parser

import torch
from rollout_setup import chain_rollout

from alignment.rl.ppo import clip_grad_norms, ppo_policy_loss, ppo_value_loss
from alignment.rl.rollout import token_logprobs


def lm_grad_norm(policy: torch.nn.Module) -> float:
    """The current norm of the language model's gradients.

    Args:
        policy: The ``PolicyWithValue``.

    Returns:
        The norm.
    """
    return torch.sqrt(sum((p.grad ** 2).sum() for p in policy.lm.parameters())).item()


def report(size: str, scale: float) -> None:
    """Prints the norms before clipping and the language model's norm after each clipping scheme.

    Args:
        size: The size preset.
        scale: Factor applied to the reward-model scores.
    """
    trainer, rollout = chain_rollout(size, scale)
    policy, cfg = trainer.policy, trainer.cfg
    mask, ids = rollout["action_mask"], rollout["input_ids"]
    logits, values = policy(ids)
    pg, _ = ppo_policy_loss(token_logprobs(logits, ids), rollout["old_logprobs"], rollout["advantages"], mask,
                            cfg["clip_eps"])
    vl = ppo_value_loss(values[:, :-1], rollout["old_values"], rollout["returns"], mask, cfg["value_clip"])
    (pg + cfg["vf_coef"] * vl).backward()
    saved = [p.grad.clone() for p in policy.parameters()]
    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])       # before the fix: one shared clip
    shared = lm_grad_norm(policy)
    for p, g in zip(policy.parameters(), saved, strict=True):
        p.grad = g.clone()
    lm_before, value_before = clip_grad_norms(policy, cfg["grad_clip"])        # the fix: two separate clips
    print(f"score scale {scale:g}: value loss {vl.item():.4f}")
    print(f"  norms before clipping   LM {lm_before:.4f}   value head {value_before:.4f}")
    print(f"  LM norm after clipping  shared clip (before the fix) {shared:.4f}   "
          f"clip_grad_norms {lm_grad_norm(policy):.4f}")


def main() -> None:
    """Runs the report for every ``--scale``."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--scale", type=float, action="append", help="score scale (repeatable; default 1 and 20)")
    args = parser.parse_args()
    for scale in args.scale or [1.0, 20.0]:
        report(args.size, scale)


if __name__ == "__main__":
    main()
