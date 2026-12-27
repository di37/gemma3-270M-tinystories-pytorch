"""KV-cache memory per sequence with one shared key/value head (MQA) and with four (MHA).

Architecture chapter, experiment 5. Pure arithmetic: 2 tensors (K and V) x KV heads x 256 channels x 18
layers x 2 bytes (bfloat16) per token, at 512 and 32,768 tokens.

Run from the repository root::

    .venv/bin/python tutorial/code/architecture/kv_cache_size.py
"""

LAYERS, HEAD_DIM, BYTES_BF16 = 18, 256, 2


def bytes_per_token(kv_heads: int) -> int:
    """KV-cache bytes one token needs across all layers.

    Args:
        kv_heads: Number of key/value heads.

    Returns:
        The size in bytes.
    """
    return 2 * kv_heads * HEAD_DIM * LAYERS * BYTES_BF16


def main() -> None:
    """Prints the cache size for both head layouts at two lengths."""
    for name, kv_heads in (("MQA (n_kv_groups=1)", 1), ("MHA (4 kv heads)", 4)):
        per_token = bytes_per_token(kv_heads)
        for tokens in (512, 32_768):
            mib = per_token * tokens / 2**20
            print(f"{name:20s} {tokens:>6,d} tokens: {mib:8.1f} MiB  ({per_token:,d} bytes/token)")


if __name__ == "__main__":
    main()
