"""Stage 7: RLHF with GRPO (Group Relative Policy Optimization).

Each step: take prompts_per_step prompts, sample group_size responses for each, score them with the
reward model, and push up the responses that beat their own group's average (no value head). A KL
term in the loss keeps the policy close to the frozen SFT model.

Usage:  python 07_grpo.py
        python 07_grpo.py --max_steps 3 --limit 50 --device cpu      (quick smoke run)
"""

from alignment.cli import parse_stage_args
from alignment.trainers.grpo import GRPOTrainer


def main() -> None:
    """Runs the stage with the command-line arguments."""
    args = parse_stage_args("grpo", __doc__.splitlines()[0])
    GRPOTrainer.from_args(args).fit()


if __name__ == "__main__":
    main()
