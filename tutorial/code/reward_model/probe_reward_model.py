"""Probes the chain's reward model with responses it never saw in training (reward-model chapter).

For each of the first ``--records`` held-out records that list required words, it scores four responses
to the record's prompt with ``runs/tutorial/<size>/reward_model/reward_model.pt``: the real story, the
story told twice (longer, nothing new), the story without its final end-of-text token, and only the
required words, twice (records whose doubled story does not fit the model's context are skipped).
None of the last three was ever a training pair. A reward model that judges stories ranks the real
story first; the table shows each response's mean score and how often it beat the real story. Anything
that beats it is something PPO and GRPO can learn to produce.

Run from the repository root::

    .venv/bin/python tutorial/code/reward_model/probe_reward_model.py [--size small] [--device auto] [--records 50] \\
        [--checkpoint runs/tutorial/small/reward_model_variants/margin/reward_model.pt]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, require, size_parser, stage_output

from collections import defaultdict

import torch

from alignment.data.instruct import encode_prompt, encode_response, get_tokenizer, load_records
from alignment.models.checkpoints import load_reward_model
from core.config import load_json_config
from core.runtime import Runtime

REAL = "the real story"


def candidates(enc, record: dict) -> dict[str, list[int]]:
    """The four responses to one record's prompt, as token ids.

    Args:
        enc: The GPT-2 tokenizer.
        record: A parsed Instruct record with ``story`` and ``words``.

    Returns:
        Name -> response ids (each ends with end-of-text except ``"no end-of-text"``).
    """
    story = record["story"]
    words = " ".join(record["words"]).capitalize() + "."
    return {
        REAL: encode_response(enc, story),
        "story told twice": encode_response(enc, story + " " + story),
        "no end-of-text": encode_response(enc, story)[:-1],
        "only the words": encode_response(enc, words + " " + words),
    }


@torch.no_grad()
def score(model: torch.nn.Module, ids: list[int], runtime: Runtime) -> float:
    """The reward of one sequence.

    Args:
        model: The reward model, on ``runtime.device``.
        ids: Prompt plus response ids.
        runtime: Device and autocast.

    Returns:
        The score.
    """
    x = torch.tensor([ids], device=runtime.device)
    with runtime.autocast():
        return model(x, torch.ones_like(x)).item()


def main() -> None:
    """Scores the candidates of every probed record and prints the summary table."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--records", type=int, default=50, help="held-out records to probe (default 50)")
    parser.add_argument("--checkpoint", default=None,
                        help="a reward model file (default: runs/tutorial/<size>/reward_model/reward_model.pt)")
    args = parser.parse_args()
    if args.records < 1:
        raise SystemExit("--records must be at least 1")
    runtime = Runtime.resolve(args.device)
    path = require(args.checkpoint or stage_output(args.size, "reward_model"))
    model = load_reward_model(path).to(runtime.device).eval()
    cfg = load_json_config(config_file(args.size, "reward_config"))
    enc = get_tokenizer()
    context = model.backbone.cfg["context_length"]
    records = [r for r in load_records(require(cfg["valid_file"]), limit=args.records) if r["words"]]
    scores: dict[str, list[float]] = defaultdict(list)
    too_long = 0
    for record in records:
        prompt = encode_prompt(enc, record)
        responses = candidates(enc, record)
        if max(len(prompt) + len(r) for r in responses.values()) > context:
            too_long += 1                      # the story told twice does not fit the model's context
            continue
        for name, response in responses.items():
            scores[name].append(score(model, prompt + response, runtime))
    print(f"{path}: {len(records) - too_long} held-out prompts with required words "
          f"({too_long} skipped: longer than the {context}-token context when told twice)")
    print(f"{'response':18s} {'mean score':>10s} {'beats the real story':>21s}")
    for name, values in scores.items():
        wins = sum(v > real for v, real in zip(values, scores[REAL], strict=True))
        beats = "-" if name == REAL else f"{wins}/{len(values)}"
        print(f"{name:18s} {sum(values) / len(values):+10.3f} {beats:>21s}")


if __name__ == "__main__":
    main()
