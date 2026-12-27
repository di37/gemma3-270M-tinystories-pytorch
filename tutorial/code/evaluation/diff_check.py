"""How many evaluation responses of PPO and GRPO are identical to the SFT model's? (evaluation chapter)

Runs the evaluator's ``respond_and_score`` (the same prompts, seed and sampling for every model) on the
chain's SFT, PPO and GRPO checkpoints, then compares each RL model's responses with SFT's: how many are
identical, where the others first differ, and how much each response's reward-model score moved.

Run from the repository root::

    .venv/bin/python tutorial/code/evaluation/diff_check.py [--size small] [--limit 16] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, require, size_parser, stage_output

from alignment.cli import parse_stage_args
from alignment.evaluation.evaluator import Evaluator
from alignment.models.checkpoints import frozen, load_lm


def first_difference(a: list[int], b: list[int]) -> int | None:
    """The first position where two token lists differ.

    Args:
        a: One response.
        b: The other.

    Returns:
        The position, or ``None`` if they are identical.
    """
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def main() -> None:
    """Scores the three models and prints the comparison with SFT."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=16, help="number of held-out prompts")
    args = parser.parse_args()
    ev = Evaluator.from_args(parse_stage_args("eval", "diff check", [
        "--config", config_file(args.size, "eval_config"), "--model_config", config_file(args.size, "model_config"),
        "--reward_model", str(require(stage_output(args.size, "reward_model"))),
        "--limit", str(args.limit), "--device", args.device]))
    out = {}
    for name in ("sft", "ppo", "grpo"):
        model = frozen(load_lm(require(stage_output(args.size, name)))[0]).to(ev.runtime.device)
        out[name] = ev.respond_and_score(model)
    for name in ("ppo", "grpo"):
        firsts = [first_difference(a, b) for a, b in zip(out["sft"][0], out[name][0], strict=True)]
        same = sum(f is None for f in firsts)
        print(f"{name}: {same}/{len(firsts)} responses identical to SFT; first differing token in the others: "
              f"{[f for f in firsts if f is not None]}")
        deltas = [round(b - a, 2) for a, b in zip(out["sft"][1], out[name][1], strict=True)]
        print(f"   RM score differences: {deltas}")


if __name__ == "__main__":
    main()
