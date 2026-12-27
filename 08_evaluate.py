"""Stage 8: compare the SFT, PPO and GRPO models on held-out prompts.

Every model gets the same prompts (valid file, records that list required Words), the same seed and
the same sampling settings. Reported per model:
  rm_score       mean reward-model score (what PPO/GRPO optimise)
  word_coverage  fraction of the prompt's Words that appear in the story (checked directly, no RM)
  eos_rate       fraction of stories that end with <|endoftext|> within max_new_tokens
  mean_length    response length in tokens
  distinct_1/2   unique words / word pairs over all stories (low = repetitive)
If rm_score rises while the others fall, the policy is gaming the reward model (reward hacking).

Usage:  python 08_evaluate.py
        python 08_evaluate.py --limit 8 --device cpu      (quick smoke run)
"""

from alignment.cli import parse_stage_args
from alignment.evaluation.evaluator import Evaluator


def main() -> None:
    """Runs the evaluation with the command-line arguments."""
    args = parse_stage_args("eval", __doc__.splitlines()[0])
    Evaluator.from_args(args).run()


if __name__ == "__main__":
    main()
