"""Streaming past the context with attention sinks, against re-reading the last ``context`` tokens (KV cache chapter).

Loads the chain's pre-trained model with a shortened ``context_length`` (``--context``, default half of
the preset's training block) and reads ``--stream x context`` tokens of the validation split (several
real stories; with the default ``--stream 2`` every position stays inside the training block). For the
tokens past the context it measures the mean loss (negative log-likelihood, lower is better) of three
ways to continue:

* ``full view``: the model sees every earlier token (the shortened context is ignored; the reference).
* ``re-read``: every step re-runs the last ``context`` tokens from position 0. This is what
  ``generate`` does past the context, with or without ``use_cache``; it is exact but each new token
  costs a whole forward pass over ``context`` tokens.
* ``sinks S``: ``forward_step`` with ``num_sink_tokens=S`` and one token at a time; the cache keeps the
  first ``S`` tokens plus the most recent ones, so memory and time per token stay flat.

Run from the repository root::

    .venv/bin/python tutorial/code/kv_cache/streaming.py [--size small] [--device cpu] [--sinks 1 4]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import config_file, pick_device, require, size_parser, stage_output

import numpy as np
import torch
import torch.nn.functional as F

from architecture.gemma3 import Gemma3Model
from core.config import TrainingConfig, load_model_config

WINDOWS_PER_FORWARD = 32                      # re-read windows run as one batch


def load_model(size: str, context: int, device: str) -> Gemma3Model:
    """The pre-trained weights in a float32 model whose ``context_length`` is ``context``.

    Args:
        size: The preset.
        context: The shortened context length.
        device: Where the model goes.

    Returns:
        The model in eval mode (the RoPE tables are not saved weights, so any context length loads).
    """
    cfg = load_model_config(config_file(size, "model_config"), dtype=torch.float32)
    model = Gemma3Model({**cfg, "context_length": context})
    model.load_state_dict(torch.load(require(stage_output(size, "pretrain")), map_location="cpu"))
    return model.to(device).eval()


def nll(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean negative log-likelihood of ``targets`` under ``logits``.

    Args:
        logits: ``(N, vocab)``.
        targets: ``(N,)`` ids.

    Returns:
        The mean loss in nats.
    """
    return F.cross_entropy(logits.float(), targets).item()


def reread_logits(model: Gemma3Model, ids: torch.Tensor, context: int) -> torch.Tensor:
    """Logits predicting tokens ``context .. L-1``, each from the ``context`` tokens before it.

    Args:
        model: The model.
        ids: ``(1, L)`` ids.
        context: Tokens each window holds.

    Returns:
        ``(L - context, vocab)``.
    """
    windows = ids[0].unfold(0, context, 1)[: ids.size(1) - context]      # window t = ids[t : t + context]
    pieces = [model(windows[i:i + WINDOWS_PER_FORWARD])[0][:, -1] for i in range(0, len(windows), WINDOWS_PER_FORWARD)]
    return torch.cat(pieces)


def sink_logits(model: Gemma3Model, ids: torch.Tensor, sinks: int, context: int) -> tuple[torch.Tensor, list[int]]:
    """Streams ``ids`` one token at a time with ``sinks`` attention sinks.

    Args:
        model: The model.
        ids: ``(1, L)`` ids.
        sinks: ``num_sink_tokens``.
        context: Positions before which the logits are not returned.

    Returns:
        ``(logits predicting tokens context .. L-1, cached entries per layer at the end)``.
    """
    cache = model.new_cache(1, num_sink_tokens=sinks)
    pieces = []
    for t in range(ids.size(1) - 1):
        logits, cache = model.forward_step(ids[:, t:t + 1], cache)
        if t >= context - 1:
            pieces.append(logits[0, -1:])
    return torch.cat(pieces), [layer.size for layer in cache.layers]


def main() -> None:
    """Prints the loss of each way of continuing past the context, and what the sink caches kept."""
    parser = size_parser(__doc__.splitlines()[0])
    parser.add_argument("--context", type=int, default=None, help="default: half the training block_size")
    parser.add_argument("--sinks", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--stream", type=int, default=2, help="stream length in contexts (default 2)")
    args = parser.parse_args()
    device = pick_device(args.device)
    context = args.context or TrainingConfig.from_json(config_file(args.size, "training_config")).block_size // 2
    model = load_model(args.size, context, device)
    data = np.memmap(require("data/processed_datasets/validation.bin"), dtype=np.uint16, mode="r")
    ids = torch.from_numpy(data[: args.stream * context].astype(np.int64))[None, :].to(device)
    targets = ids[0, context:]
    print(f"[{device}] context {context}, stream of {ids.size(1)} tokens; loss on the {len(targets)} tokens past "
          f"the context (sliding_window {model.cfg['sliding_window']})")
    full = load_model(args.size, ids.size(1), device)              # long enough to see the whole stream
    runs = {"full view": lambda: (full(ids)[0][0, context - 1:-1], None),
            "re-read": lambda: (reread_logits(model, ids, context), None)}
    for s in args.sinks:
        runs[f"sinks {s}"] = lambda s=s: sink_logits(model, ids, s, context)
    with torch.no_grad():
        for name, run in runs.items():
            logits, kept = run()
            extra = f"   cache entries per layer at the end: {kept}" if kept else ""
            print(f"  {name:10s} loss {nll(logits, targets):.4f}{extra}")


if __name__ == "__main__":
    main()
