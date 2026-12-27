"""Stage 4: supervised fine-tuning (SFT) on TinyStories-Instruct.

Teaches the pre-trained model to follow our prompt template:

    Write a story.
    Words: <required words>
    Features: <e.g. Dialogue, BadEnding>
    Summary: <one sentence>
    Story: <the model writes the story here and ends it with <|endoftext|>>

Usage:  python 04_sft.py                      (full run, config/sft_config.json)
        python 04_sft.py --max_steps 20 --limit 200 --device cpu      (quick smoke run)
"""

from alignment.cli import parse_stage_args
from alignment.trainers.sft import SFTTrainer


def main() -> None:
    """Runs the stage with the command-line arguments."""
    args = parse_stage_args("sft", __doc__.splitlines()[0])
    SFTTrainer.from_args(args).fit()


if __name__ == "__main__":
    main()
