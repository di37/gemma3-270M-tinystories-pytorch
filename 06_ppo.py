"""Stage 6: RLHF with PPO.

Each step: sample responses to a batch of prompts from the policy, score them with the reward model,
subtract a KL penalty against the frozen SFT model, estimate advantages with GAE and the value head,
then take ppo_epochs clipped-PPO gradient steps on that batch.

Usage:  python 06_ppo.py
        python 06_ppo.py --max_steps 3 --limit 50 --device cpu      (quick smoke run)
"""

from alignment.cli import parse_stage_args
from alignment.trainers.ppo import PPOTrainer


def main() -> None:
    """Runs the stage with the command-line arguments."""
    args = parse_stage_args("ppo", __doc__.splitlines()[0])
    PPOTrainer.from_args(args).fit()


if __name__ == "__main__":
    main()
