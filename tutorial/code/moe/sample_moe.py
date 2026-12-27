"""Loads a trained MoE run, shows which experts each token of a sentence goes to, and samples a story (MoE chapter).

Rebuilds the model of ``runs/tutorial/<size>/moe/<name>/`` from its ``summary.json`` (the MoE settings)
and the preset's model config, loads ``best_model_params.pt``, routes one sentence and prints, for
every token, the two experts the router of each MoE layer picked. Then it samples one story with the
KV cache (``generate(..., use_cache=True)``; MoE blocks inherit the cached path of the dense block).

Run from the repository root::

    .venv/bin/python tutorial/code/moe/sample_moe.py [--size small] [--name aux] [--device auto]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, config_file, pick_device, require, size_parser

import json

import tiktoken
import torch

from alignment.data.instruct import EOS_ID
from core.config import load_model_config
from moe import MoEConfig, MoEGemma3Model, build_model

SENTENCE = "Lily saw a big dog. She said, \"Hello, dog!\" and they played in the park."
PROMPT = "Once upon a time"


def load_run(size: str, name: str, device: str) -> MoEGemma3Model:
    """The trained MoE model of one run.

    Args:
        size: The preset.
        name: The run folder under ``runs/tutorial/<size>/moe/``.
        device: Where the model goes.

    Returns:
        The model in eval mode, float32 weights.
    """
    run = RUNS / size / "moe" / name
    summary = json.loads(require(run / "summary.json").read_text())
    cfg = load_model_config(config_file(size, "model_config"), dtype=torch.float32)
    model = build_model(cfg, MoEConfig.from_dict(summary["moe"]))
    model.load_state_dict(torch.load(require(run / "best_model_params.pt"), map_location="cpu"))
    return model.to(device).eval()


def show_routing(model: MoEGemma3Model, enc: tiktoken.Encoding, device: str) -> None:
    """Prints the experts each MoE layer chose for every token of ``SENTENCE``.

    Args:
        model: The trained model.
        enc: The GPT-2 tokenizer.
        device: Where the model runs.
    """
    ids = enc.encode_ordinary(SENTENCE)
    chosen = []
    hooks = [ff.router.register_forward_hook(lambda m, i, out: chosen.append(out.indices.tolist()))
             for ff in model.moe_feedforwards()]
    with torch.no_grad():
        model(torch.tensor([ids], device=device))
    for hook in hooks:
        hook.remove()
    layers = ", ".join(f"block {i}" for i in model.moe_layer_indices)
    print(f"experts chosen per token ({layers}):")
    for t, token in enumerate(ids):
        picks = "  ".join(str(layer[t]) for layer in chosen)
        print(f"  {enc.decode([token])!r:10s} {picks}")


def main() -> None:
    """Shows the routing of one sentence and samples one story."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--name", default="aux", help="run folder under runs/tutorial/<size>/moe/")
    args = parser.parse_args()
    device = pick_device(args.device)
    model = load_run(args.size, args.name, device)
    enc = tiktoken.get_encoding("gpt2")
    show_routing(model, enc, device)
    torch.manual_seed(2024)
    context = torch.tensor([enc.encode_ordinary(PROMPT)], device=device)
    out = model.generate(context, 120, temperature=0.8, top_k=50, eos_id=EOS_ID, use_cache=True)
    new = out[0, context.size(1):].tolist()
    print(f"story ({len(new)} new tokens, ended with <|endoftext|>: {new[-1] == EOS_ID}):")
    print(PROMPT + enc.decode([t for t in new if t != EOS_ID]))


if __name__ == "__main__":
    main()
