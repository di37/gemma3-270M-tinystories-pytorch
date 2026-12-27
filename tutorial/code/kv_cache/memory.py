"""KV cache memory of every size preset, from ``block.kv_cache.kv_cache_bytes`` (KV cache chapter).

For each preset and a few sequence lengths, prints what the cache of one sequence holds in bf16: the
sliding-window layers (a rolling buffer of ``sliding_window`` tokens each), the full-attention layers
(every token), the total, and two what-ifs: every layer keeping every token (no rolling buffer), and
every layer keeping every token with one key/value head per query head (no multi-query attention either).

Run from the repository root::

    .venv/bin/python tutorial/code/kv_cache/memory.py [--batch_size 1]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import SIZES, config_file

import argparse

from block.kv_cache import SLIDING, kv_cache_bytes
from core.config import load_model_config

BF16 = 2                                   # bytes per cached value
LENGTHS = (512, 1024, 4096, 32768)


def mib(n: int) -> str:
    """Formats a byte count in KiB below 1 MiB, else in MiB.

    Args:
        n: Bytes.

    Returns:
        E.g. ``"  12.0 KiB"`` or ``" 103.5 MiB"``.
    """
    return f"{n / 2**10:7.1f} KiB" if n < 2**20 else f"{n / 2**20:7.1f} MiB"


def report(size: str, batch_size: int) -> None:
    """Prints the table of one preset.

    Args:
        size: The preset.
        batch_size: Sequences in the batch.
    """
    cfg = load_model_config(config_file(size, "model_config"))
    n_local = sum(t == SLIDING for t in cfg["layer_types"])
    per_token = 2 * cfg["n_kv_groups"] * cfg["head_dim"] * BF16
    print(f"{size}: {cfg['n_layers']} layers ({n_local} sliding, {cfg['n_layers'] - n_local} full), "
          f"window {cfg['sliding_window']}, {cfg['n_kv_groups']} KV head x {cfg['head_dim']} "
          f"-> {per_token} bytes per token per layer, context {cfg['context_length']:,}")
    mha = {**cfg, "n_kv_groups": cfg["n_heads"]}
    for seq_len in LENGTHS:
        if seq_len > cfg["context_length"]:
            continue
        out = kv_cache_bytes(cfg, batch_size, seq_len, bytes_per_value=BF16)
        no_mqa = kv_cache_bytes(mha, batch_size, seq_len, bytes_per_value=BF16)["all_global"]
        print(f"  {seq_len:6,d} tokens: local {mib(out['local'])}  global {mib(out['global'])}  "
              f"total {mib(out['total'])} | every layer global {mib(out['all_global'])}  "
              f"and {cfg['n_heads']} KV heads {mib(no_mqa)}")


def main() -> None:
    """Prints the table of every preset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()
    for size in SIZES:
        report(size, args.batch_size)


if __name__ == "__main__":
    main()
