"""What the KV cache holds, layer by layer, and a check that cached logits equal uncached ones (KV cache chapter).

Loads the chain's pre-trained model (``runs/tutorial/<size>/pretrain/best_model_params.pt``) in float32,
feeds a story prompt that is longer than the sliding window through ``forward_step`` (the prompt in one
chunk, then one token at a time), and prints every layer's cache: its class, the shape of its keys and
which slots it keeps. Then it runs the same tokens through the plain ``forward`` and prints the largest
difference between the two sets of logits.

Run from the repository root::

    .venv/bin/python tutorial/code/kv_cache/inspect_cache.py [--size small] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import numpy as np
import torch

from alignment.models.checkpoints import load_pretrained
from block.kv_cache import ModelCache

ONE_AT_A_TIME = 8           # tokens fed singly after the prompt


def story_tokens(n: int) -> torch.Tensor:
    """The first ``n`` tokens of the validation split (a real story, never trained on).

    Args:
        n: Number of tokens.

    Returns:
        ``(1, n)`` int64 ids.
    """
    data = np.memmap(require("data/processed_datasets/validation.bin"), dtype=np.uint16, mode="r")
    return torch.from_numpy(data[:n].astype(np.int64))[None, :]


def describe(cache: ModelCache, layer_types: list[str]) -> None:
    """Prints one line per layer: cache class, key shape, kept slots.

    Args:
        cache: The model's cache.
        layer_types: ``model.cfg["layer_types"]``.
    """
    print(f"next_slot = {cache.next_slot} tokens fed")
    for i, (layer, kind) in enumerate(zip(cache.layers, layer_types, strict=True)):
        slots = layer.slots.tolist()
        window = f", window {layer.window}" if hasattr(layer, "window") else ""
        print(f"  layer {i} {kind:17s} {type(layer).__name__:14s}{window:13s} keys {tuple(layer.keys.shape)}"
              f"  slots {slots[0]}..{slots[-1]} ({len(slots)} kept)")


def main() -> None:
    """Fills a cache, describes it and compares cached with uncached logits."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    device = pick_device(args.device)
    model, cfg = load_pretrained(require(stage_output(args.size, "pretrain")), config_file(args.size, "model_config"))
    model = model.to(device).eval()
    prompt_len = cfg["sliding_window"] + 72               # longer than the window, so the rolling buffer rolls
    ids = story_tokens(prompt_len + ONE_AT_A_TIME).to(device)
    with torch.no_grad():
        logits, cache = model.forward_step(ids[:, :prompt_len], model.new_cache(1))
        pieces = [logits]
        for t in range(prompt_len, ids.size(1)):
            logits, cache = model.forward_step(ids[:, t:t + 1], cache)
            pieces.append(logits)
        cached = torch.cat(pieces, dim=1)
        uncached, _ = model(ids)
    print(f"[{device}] prompt of {prompt_len} tokens in one chunk, then {ONE_AT_A_TIME} tokens one at a time; "
          f"sliding_window {cfg['sliding_window']}, {cfg['n_kv_groups']} key/value head of {cfg['head_dim']}")
    describe(cache, cfg["layer_types"])
    diff = (cached - uncached).abs().max().item()
    same = torch.equal(cached.argmax(-1), uncached.argmax(-1))
    print(f"max |cached - uncached| logit difference: {diff:.2e}; same argmax at every position: {same}")


if __name__ == "__main__":
    main()
