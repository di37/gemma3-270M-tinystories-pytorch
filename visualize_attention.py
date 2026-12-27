"""Draw per-head attention maps of any checkpoint for one prompt, local vs global layers compared.

Writes ``layerNN_<type>.png`` (one heatmap per head) for every layer and ``local_vs_global.png``
(head-averaged maps of the first sliding and the first full layer, and how far back every layer looks)
to ``--out_dir``. With ``--logger tensorboard`` it also logs every layer's Q/K/V histograms and mean
attention distance to ``<out_dir>/tensorboard/attention_log``.

Usage:  python visualize_attention.py --prompt "Once upon a time, there was a little dog."
        python visualize_attention.py --checkpoint data/models/sft_model.pt --instruction "A cat naps." \\
            --layers 0 5 --logger tensorboard
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from alignment.data.instruct import get_tokenizer
from analysis.attention import LayerAttention, capture_attention, log_qkv_histograms, mean_attention_distance
from analysis.cli import add_prompt_args, checkpoint_parser, open_checkpoint, prompt_from_args, require_positive
from analysis.generation import encode_text
from analysis.plots import save_attention_figures, token_labels
from core.run_logger import BACKENDS, RunLogger

DEFAULT_OUT_DIR = "data/models/attention"
LOG_NAME = "attention_log.jsonl"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses and checks the command line.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed arguments.
    """
    parser = checkpoint_parser(__doc__.splitlines()[0])
    add_prompt_args(parser)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="where the PNGs go")
    parser.add_argument("--max_tokens", type=int, default=48, help="keep the first max_tokens prompt tokens")
    parser.add_argument("--layers", type=int, nargs="*", default=None, help="per-head heatmaps only for these")
    parser.add_argument("--logger", choices=("none",) + BACKENDS, default="none",
                        help="also log Q/K/V histograms (tensorboard / wandb)")
    args = parser.parse_args(argv)
    require_positive(max_tokens=args.max_tokens)
    return args


def summary_lines(maps: list[LayerAttention]) -> list[str]:
    """The printed per-layer table.

    Args:
        maps: Output of ``capture_attention``.

    Returns:
        A header and one line per layer with its type and mean attention distance.
    """
    lines = ["layer  type               mean distance (tokens)"]
    lines += [f"{m.layer:>5}  {m.attn_type:<18} {mean_attention_distance(m):>8.2f}" for m in maps]
    return lines


def log_maps(maps: list[LayerAttention], backend: str, out_dir: Path, config: dict) -> None:
    """Logs Q/K/V histograms and per-layer attention distances with ``RunLogger``.

    Args:
        maps: Output of ``capture_attention``.
        backend: A ``RunLogger`` backend.
        out_dir: The local log goes to ``<out_dir>/attention_log.jsonl`` (TensorBoard next to it).
        config: Settings recorded with the run.
    """
    with RunLogger(backend=backend, project="gemma3-attention", config=config, log_path=out_dir / LOG_NAME) as run:
        log_qkv_histograms(run, maps, step=0)
        run.log({f"{m.name}/mean_distance": mean_attention_distance(m) for m in maps}, step=0)


def main(argv: Sequence[str] | None = None) -> None:
    """Loads the checkpoint, captures attention for the prompt, writes the PNGs and prints a summary.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).
    """
    args = parse_args(argv)
    prompt = prompt_from_args(args)
    loaded, runtime = open_checkpoint(args)
    enc = get_tokenizer()
    ids = encode_text(enc, prompt)[:args.max_tokens]
    input_ids = torch.tensor([ids], device=runtime.device)
    with runtime.autocast():
        maps = capture_attention(loaded.model, input_ids)
    out_dir = Path(args.out_dir)
    written = save_attention_figures(maps, token_labels(enc, ids), out_dir, layers=args.layers)
    print(f"[attention] {len(ids)} tokens, {len(maps)} layers; wrote {len(written)} PNGs to {out_dir}")
    print("\n".join(summary_lines(maps)))
    if args.logger != "none":
        log_maps(maps, args.logger, out_dir, {"checkpoint": str(args.checkpoint), "prompt": prompt})


if __name__ == "__main__":
    main()
