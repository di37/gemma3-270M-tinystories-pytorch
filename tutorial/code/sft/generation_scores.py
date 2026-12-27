"""Exact match and token F1 of greedy generations, for any checkpoints side by side (SFT chapter).

The same measurement ``04_sft.py`` makes when the SFT config sets ``eval_generate_n``: the first ``--n``
held-out SFT examples (the preset's ``valid_file``, ``num_eval_examples`` and ``max_len``), the prompt
fed to the model, greedy decoding (temperature 0) for at most ``eval_max_new_tokens`` tokens, and the
text compared with the gold story by ``alignment.evaluation.metrics.match_scores``. Use it to see what
SFT changed: by default it scores the chain's pre-trained model and its SFT model. Then it prints the
first example's gold story and each model's generation, shortened.

Run from the repository root::

    .venv/bin/python tutorial/code/sft/generation_scores.py [--size small] [--device auto] [--n 16] \\
        [--checkpoints pretrain sft runs/tutorial/small/sft_variants/length/sft_model.pt]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import STAGES, VALID_FILE, config_file, require, size_parser, stage_output

import torch

from alignment.data.instruct import EOS_ID, get_tokenizer, load_records
from alignment.data.sft import encode_examples, split_example
from alignment.evaluation.metrics import match_scores
from alignment.rl.sampling import generate
from analysis.checkpoints import load_checkpoint
from core.config import load_json_config
from core.runtime import Runtime

SHOWN_CHARS = 160


def checkpoint_path(size: str, name: str) -> str:
    """A chain stage name (``pretrain``, ``sft``, ...) or a file path, as a path.

    Args:
        size: The size preset.
        name: A stage of the chain or a checkpoint file.

    Returns:
        The checkpoint's path.
    """
    return stage_output(size, name) if name in STAGES else name


def held_out_pairs(size: str, n: int, context_length: int) -> list[tuple[list[int], list[int]]]:
    """The first ``n`` held-out SFT examples, split into prompt and gold response.

    Args:
        size: The size preset (its SFT config gives the file, the slice and ``max_len``).
        n: How many examples.
        context_length: The model's context; ``max_len`` is capped by it, as in ``SFTTrainer``.

    Returns:
        ``[(prompt_ids, response_ids), ...]``.
    """
    cfg = load_json_config(config_file(size, "sft_config"))
    records = load_records(require(cfg.get("valid_file", VALID_FILE)), limit=cfg["num_eval_examples"])
    examples, _ = encode_examples(get_tokenizer(), records, min(cfg["max_len"], context_length))
    return [split_example(e) for e in examples[:n]]


def decode(ids: list[int]) -> str:
    """Response ids to text without a trailing end-of-text, as ``SFTTrainer`` decodes them.

    Args:
        ids: Generated or gold response ids.

    Returns:
        The stripped text.
    """
    return get_tokenizer().decode(ids[:-1] if ids[-1:] == [EOS_ID] else ids).strip()


@torch.no_grad()
def greedy_texts(model: torch.nn.Module, prompts: list[list[int]], max_new: int, batch_size: int,
                 runtime: Runtime) -> list[str]:
    """Greedy generations for a list of prompts, in batches.

    Args:
        model: The language model, on ``runtime.device``.
        prompts: Prompt ids.
        max_new: Most new tokens per prompt.
        batch_size: Prompts per batch.
        runtime: Device and autocast.

    Returns:
        The decoded generations.
    """
    outputs: list[list[int]] = []
    for start in range(0, len(prompts), batch_size):
        outputs += generate(model, prompts[start:start + batch_size], max_new, temperature=0.0,
                            ctx=runtime.autocast())
    return [decode(o) for o in outputs]


def shorten(text: str) -> str:
    """The first ``SHOWN_CHARS`` characters of a text on one line.

    Args:
        text: Any text.

    Returns:
        The shortened text.
    """
    flat = " ".join(text.split())
    return flat if len(flat) <= SHOWN_CHARS else flat[:SHOWN_CHARS] + " ..."


def main() -> None:
    """Scores every checkpoint and prints the first example's generations."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=16, help="held-out examples to generate (default 16)")
    parser.add_argument("--checkpoints", nargs="+", default=["pretrain", "sft"],
                        help="chain stage names or checkpoint files (default: pretrain sft)")
    args = parser.parse_args()
    if args.n < 1:
        raise SystemExit("--n must be at least 1")
    cfg = load_json_config(config_file(args.size, "sft_config"))
    runtime = Runtime.resolve(args.device)
    print(runtime.describe())
    texts: dict[str, list[str]] = {}
    golds: list[str] = []
    for name in args.checkpoints:
        path = require(checkpoint_path(args.size, name))
        loaded = load_checkpoint(path, config_file(args.size, "model_config"))
        model = loaded.model.to(runtime.device)
        pairs = held_out_pairs(args.size, args.n, loaded.model_config["context_length"])
        golds = [decode(g) for _, g in pairs]
        room = loaded.model_config["context_length"] - max(len(p) for p, _ in pairs)
        max_new = min(cfg.get("eval_max_new_tokens", 128), room)
        texts[str(path)] = greedy_texts(model, [p for p, _ in pairs], max_new, cfg["batch_size"], runtime)
        scores = match_scores(texts[str(path)], golds)
        print(f"{path}: exact match {scores['exact_match']:.3f} | token F1 {scores['token_f1']:.3f} "
              f"({len(pairs)} greedy generations)")
    print(f"\nheld-out example 0, gold: {shorten(golds[0])}")
    for path, generated in texts.items():
        print(f"{path}: {shorten(generated[0])}")


if __name__ == "__main__":
    main()
