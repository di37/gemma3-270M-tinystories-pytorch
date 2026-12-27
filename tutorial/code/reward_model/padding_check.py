"""Right padding does not change a reward score (reward-model chapter).

The chain's SFT model (``runs/tutorial/<size>/sft/sft_model.pt``) wrapped in a fresh reward head (seed 0)
scores pair 296 of the reward slice in a padded batch and the rejected story on its own: the scores are
identical, because the score is read at the last real token and attention is causal. It also checks that
``logits(hidden_states(x))`` equals ``model(x)``. The scores themselves mean nothing (the head is untrained).

Run from the repository root::

    .venv/bin/python tutorial/code/reward_model/padding_check.py [--size small]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import REJECTION_MIX, TRAIN_FILE, require, size_parser, stage_output

import random

import torch

from alignment.data.instruct import get_tokenizer, load_records
from alignment.data.preferences import build_pairs, collate_pairs, encode_pair
from alignment.models.checkpoints import load_lm
from alignment.models.reward_model import RewardModel, last_token_index


def main() -> None:
    """Prints the padded batch's layout and the scores with and without padding."""
    args = size_parser(__doc__.splitlines()[0], device=False).parse_args()
    torch.manual_seed(0)
    lm, _, _ = load_lm(require(stage_output(args.size, "sft")))
    rm = RewardModel(lm).eval()
    records = load_records(require(TRAIN_FILE), limit=400, skip=20000)
    pair = build_pairs(records, random.Random(1234), REJECTION_MIX)[296]
    chosen, rejected = encode_pair(get_tokenizer(), pair, max_len=256)
    ids, mask = collate_pairs([(chosen, rejected)])
    end = len(rejected)
    print("ids", tuple(ids.shape), "| last real index", last_token_index(mask).tolist())
    window = slice(end - 2, end + 3)
    print(f"rejected row {end - 2}..{end + 2}:", ids[1, window].tolist(), "mask", mask[1, window].tolist())
    with torch.no_grad():
        print("logits(hidden_states(x)) == model(x):", torch.equal(lm.logits(lm.hidden_states(ids)), lm(ids)[0]))
        print("scores in the padded batch:", [round(s, 6) for s in rm(ids, mask).tolist()])
        alone = rm(torch.tensor([rejected]), torch.ones(1, len(rejected), dtype=torch.long))
        print("rejected scored on its own:", round(alone.item(), 6))


if __name__ == "__main__":
    main()
