"""Which gradients reach the language model: the value head on attached vs detached hidden states (PPO chapter).

On a rollout of the chain's models (``rollout_setup.py``, CPU), with the reward-model scores multiplied by
``--scale``: the gradient norm the policy loss sends into the language model, and the one the value loss
would send with and without ``hidden.detach()``. Only the attached value gradient grows with the scale.

Run from the repository root::

    .venv/bin/python tutorial/code/ppo/detach_demo.py [--size small] [--scale 1] [--scale 20]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import size_parser

import torch
from rollout_setup import chain_rollout

from alignment.models.heads import float32_head
from alignment.rl.ppo import ppo_policy_loss, ppo_value_loss
from alignment.rl.rollout import token_logprobs


def grad_norm(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    """The norm of the gradient of ``loss`` with respect to ``params`` (0 if none of them is used).

    Args:
        loss: A scalar loss whose graph is kept.
        params: The parameters.

    Returns:
        The gradient norm.
    """
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    used = [g for g in grads if g is not None]
    return torch.sqrt(sum((g ** 2).sum() for g in used)).item() if used else 0.0


def report(size: str, scale: float) -> None:
    """Prints the four gradient norms for one score scale.

    Args:
        size: The size preset.
        scale: Factor applied to the reward-model scores.
    """
    trainer, rollout = chain_rollout(size, scale)
    policy, lm = trainer.policy, trainer.policy.lm
    mask, ids = rollout["action_mask"], rollout["input_ids"]
    lm_params, head_params = list(lm.parameters()), list(policy.value_head.parameters())
    hidden = lm.hidden_states(ids)
    pg, _ = ppo_policy_loss(token_logprobs(lm.logits(hidden), ids), rollout["old_logprobs"],
                            rollout["advantages"], mask, 0.2)
    value_loss = {}
    for name, h in (("detached", hidden.detach()), ("attached", hidden)):
        values = float32_head(policy.value_head, h)[:, :-1]
        value_loss[name] = ppo_value_loss(values, rollout["old_values"], rollout["returns"], mask, 0.2)
    print(f"score scale {scale:g}: policy loss {pg.item():+.4f}   value loss {value_loss['attached'].item():.4f}")
    print(f"LM grad norm from the policy loss            : {grad_norm(pg, lm_params):.4f}")
    print(f"LM grad norm from 0.5 * value loss, attached : {grad_norm(0.5 * value_loss['attached'], lm_params):.4f}")
    print(f"LM grad norm from 0.5 * value loss, detached : {grad_norm(0.5 * value_loss['detached'], lm_params):.4f}")
    print(f"value-head grad norm from 0.5 * value loss  : {grad_norm(0.5 * value_loss['detached'], head_params):.4f}")


def main() -> None:
    """Runs the report for every ``--scale``."""
    parser = size_parser(__doc__.splitlines()[0], device=False)
    parser.add_argument("--scale", type=float, action="append", help="score scale (repeatable; default 1 and 20)")
    args = parser.parse_args()
    for scale in args.scale or [1.0, 20.0]:
        report(args.size, scale)
        print()


if __name__ == "__main__":
    main()
