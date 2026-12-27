"""Generate text from any checkpoint: pre-trained (02), SFT (04), PPO (06), GRPO (07).

The file format is detected; ``--model_config`` is only read for ``best_model_params.pt``, which stores
weights without their shape. Sampling stops at ``<|endoftext|>`` or after ``--max_new_tokens``.

Usage:  python sample.py --prompt "Once upon a time"
        python sample.py --checkpoint data/models/sft_model.pt --instruction "A dog finds a ball." \\
            --words "dog, ball" --features Dialogue --num_samples 3
        python sample.py --checkpoint data/models/ppo_policy.pt --temperature 0 --max_new_tokens 100
        python sample.py --prompt "Once upon a time" --top_k 0 --top_p 0.9      # nucleus sampling
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from alignment.data.instruct import get_tokenizer
from analysis.cli import add_prompt_args, checkpoint_parser, open_checkpoint, prompt_from_args, require_positive
from analysis.generation import Completion, encode_text, sample_completions


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses and checks the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed arguments.

    Raises:
        SystemExit: On unknown or out-of-range arguments.
    """
    parser = checkpoint_parser(__doc__.splitlines()[0])
    add_prompt_args(parser)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top_k", type=int, default=50, help="sample among the top_k tokens (0 = all)")
    parser.add_argument("--top_p", type=float, default=None,
                        help="nucleus sampling: keep the most likely tokens up to this total probability, in (0, 1]")
    parser.add_argument("--num_samples", type=int, default=1)
    args = parser.parse_args(argv)
    require_positive(max_new_tokens=args.max_new_tokens, num_samples=args.num_samples)
    if args.temperature < 0 or args.top_k < 0:
        raise SystemExit("--temperature and --top_k must not be negative")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        raise SystemExit(f"--top_p must be in (0, 1], got {args.top_p}")
    return args


def format_sample(index: int, total: int, prompt: str, completion: Completion, text: str) -> str:
    """One sample as printed: a header saying how it ended, then the prompt and its continuation.

    Args:
        index: 1-based sample number.
        total: Number of samples.
        prompt: The prompt text.
        completion: The sampled continuation.
        text: Its decoded text.

    Returns:
        The block of text to print.
    """
    ending = "ended with <|endoftext|>" if completion.ended else "stopped at --max_new_tokens"
    return f"--- sample {index}/{total} ({len(completion.ids)} tokens, {ending}) ---\n{prompt}{text}"


def main(argv: Sequence[str] | None = None) -> None:
    """Loads the checkpoint, samples and prints every continuation.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Raises:
        SystemExit: On bad arguments, a missing checkpoint, or a prompt that does not fit the context.
    """
    args = parse_args(argv)
    prompt = prompt_from_args(args)
    loaded, runtime = open_checkpoint(args)
    enc = get_tokenizer()
    try:
        completions = sample_completions(loaded.model, encode_text(enc, prompt), args.num_samples,
                                         args.max_new_tokens, temperature=args.temperature,
                                         top_k=args.top_k or None, ctx=runtime.autocast(), top_p=args.top_p)
    except ValueError as err:
        raise SystemExit(f"{err}; shorten the prompt or lower --max_new_tokens") from err
    for i, completion in enumerate(completions, start=1):
        print(format_sample(i, len(completions), prompt, completion, completion.text(enc)), flush=True)


if __name__ == "__main__":
    main()
