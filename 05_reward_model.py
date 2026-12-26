"""Stage 5: train a reward model on automatically built preference pairs.

Reward model = SFT backbone + Linear(emb_dim, 1) on the last real token. For every Instruct record,
chosen = its own story; rejected = another record's story, the story cut short, or the story's
sentences shuffled (config "rejection_mix"). Loss: -log sigmoid(score(chosen) - score(rejected)).

Usage:  python 05_reward_model.py
        python 05_reward_model.py --max_steps 20 --limit 200 --device cpu      (quick smoke run)
"""

from alignment.cli import parse_stage_args
from alignment.trainers.reward import RewardModelTrainer


def main() -> None:
    """Runs the stage with the command-line arguments."""
    args = parse_stage_args("reward", __doc__.splitlines()[0])
    RewardModelTrainer.from_args(args).fit()


if __name__ == "__main__":
    main()
