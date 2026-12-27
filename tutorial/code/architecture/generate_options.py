"""The newer options of ``Gemma3Model.generate``: ``top_p`` and ``use_cache`` (architecture chapter).

On the preset's model with random weights (seed 0, CPU or the chosen device):

* the same seeded sampling with and without nucleus sampling (``top_p``), and the number of tokens the
  nucleus keeps for one next-token distribution;
* greedy decoding with and without the KV cache (``use_cache=True``), which must give the same tokens.
  The cache itself, and its speed, are the subject of the KV-cache chapter.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/generate_options.py [--size tiny|small|full] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, size_parser

import torch

from architecture import Gemma3Model, load_model_config
from core.sampling import top_p_filter

PROMPT = [[7454, 2402, 257, 640]]          # GPT-2 ids of "Once upon a time"
NEW_TOKENS = 40


def new_tokens(model: Gemma3Model, prompt: torch.Tensor, **kwargs: object) -> list[int]:
    """Runs ``generate`` once and returns only the new tokens.

    Args:
        model: The model.
        prompt: ``(1, T)`` prompt ids on the model's device.
        **kwargs: Passed to ``generate``.

    Returns:
        The ``NEW_TOKENS`` generated ids.
    """
    out = model.generate(prompt, max_new_tokens=NEW_TOKENS, **kwargs)
    return out[0, prompt.size(1):].tolist()


def main() -> None:
    """Prints sampled tokens with and without top-p, the nucleus size, and the cache comparison."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    torch.manual_seed(0)
    model = Gemma3Model(load_model_config(config_file(args.size, "model_config"), dtype=torch.float32))
    model = model.to(device).eval()
    prompt = torch.tensor(PROMPT, device=device)
    for top_p in (None, 0.5):
        torch.manual_seed(1)
        tokens = new_tokens(model, prompt, temperature=1.0, top_p=top_p)
        print(f"sampled, top_p={top_p}: first 8 new ids {tokens[:8]}")
    with torch.no_grad():
        logits, _ = model(prompt)
    kept = torch.isfinite(top_p_filter(logits[:, -1].float(), 0.5)).sum().item()
    print(f"next-token distribution of the random model: top_p=0.5 keeps {kept} of {logits.size(-1)} tokens")
    plain = new_tokens(model, prompt, temperature=0)
    cached = new_tokens(model, prompt, temperature=0, use_cache=True)
    print(f"greedy, {NEW_TOKENS} new tokens: first 8 {plain[:8]}; identical with use_cache=True: {plain == cached}")


if __name__ == "__main__":
    main()
