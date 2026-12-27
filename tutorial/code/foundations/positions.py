"""Token embeddings and the two classic ways to add position: learned and sinusoidal (foundations chapter).

1. A token embedding is a lookup table: row ``i`` is the vector of token ``i`` (the same as a one-hot
   vector times the table).
2. Learned positions: a second table, one row per position, added to the token vectors.
3. Sinusoidal positions (Vaswani et al. 2017): fixed sines and cosines. Prints the first rows, how the
   similarity of two positions falls with their distance, and checks that moving ``k`` positions is a
   rotation of every (sin, cos) pair, the idea RoPE builds on (architecture chapter).

Writes ``runs/tutorial/<size>/foundations/sinusoidal_positions.png``.

Run from the repository root::

    .venv/bin/python tutorial/code/foundations/positions.py [--size tiny|small|full] [--device cpu]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from tutorial_lib import RUNS, pick_device, size_parser

import torch

VOCAB = ["the", "cat", "sat", "on", "a", "mat"]
DIVERGING = ("#0e3d7e", "#257de0", "#efefef", "#ec4647", "#a32627")   # blue <-> red, gray midpoint


def sinusoidal_table(n_positions: int, dim: int, base: float = 10_000.0) -> torch.Tensor:
    """The sinusoidal position table: ``PE[p, 2i] = sin(p / base^(2i/dim))``, ``PE[p, 2i+1] = cos(...)``.

    Args:
        n_positions: Rows (positions 0 .. n_positions - 1).
        dim: Columns (must be even).
        base: The wavelength base (10,000 in the original transformer).

    Returns:
        A ``(n_positions, dim)`` float32 tensor with values in [-1, 1].
    """
    positions = torch.arange(n_positions, dtype=torch.float32)[:, None]
    freqs = base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)       # one frequency per pair
    angles = positions * freqs[None, :]
    table = torch.empty(n_positions, dim)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


def rotation_error(table: torch.Tensor, shift: int, base: float = 10_000.0) -> float:
    """Largest error when position ``p + shift`` is predicted by rotating every (sin, cos) pair of ``p``.

    Args:
        table: A sinusoidal table from ``sinusoidal_table``.
        shift: How many positions to move.
        base: The base the table was built with.

    Returns:
        ``max |R(shift) PE[p] - PE[p + shift]|`` over all positions and pairs.
    """
    dim = table.size(1)
    turn = shift * base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    sin_p, cos_p = table[:-shift, 0::2], table[:-shift, 1::2]
    sin_next = sin_p * torch.cos(turn) + cos_p * torch.sin(turn)       # sin(a + b)
    cos_next = cos_p * torch.cos(turn) - sin_p * torch.sin(turn)       # cos(a + b)
    return max((sin_next - table[shift:, 0::2]).abs().max().item(), (cos_next - table[shift:, 1::2]).abs().max().item())


def show_embeddings(device: str) -> None:
    """Prints a token lookup, its one-hot equivalent and the sum with learned position vectors.

    Args:
        device: Where the tensors live.
    """
    torch.manual_seed(0)
    tok_table = torch.randn(len(VOCAB), 4).to(device)      # drawn on the CPU: same numbers everywhere
    ids = torch.tensor([VOCAB.index(w) for w in ("the", "cat", "sat")], device=device)
    print("token ids of 'the cat sat':", ids.tolist())
    print("embedding rows (lookup):\n", tok_table[ids].cpu().numpy().round(3))
    one_hot = torch.nn.functional.one_hot(ids, len(VOCAB)).float()
    print("one-hot @ table equals the lookup:", torch.allclose(one_hot @ tok_table, tok_table[ids]))
    pos_table = torch.randn(8, 4).to(device)                       # learned: trained like any weight
    x = tok_table[ids] + pos_table[: len(ids)]
    print("token + learned position, shape", tuple(x.shape), "\n", x.cpu().numpy().round(3))


def show_sinusoidal(out_dir: Path) -> None:
    """Prints the sinusoidal table, similarity by distance and the rotation check; saves the heatmap.

    Args:
        out_dir: Folder for the PNG.
    """
    print("\nsinusoidal, dim 8, positions 0-4 (columns: sin, cos of pair 0, sin, cos of pair 1, ...):")
    print(sinusoidal_table(5, 8).numpy().round(3))
    table = sinusoidal_table(64, 64)
    sims = {d: (table[20] @ table[20 + d]).item() for d in (0, 1, 2, 4, 8, 16, 32)}
    print("dot product of position 20 with position 20 + d (dim 64):",
          ", ".join(f"d={d}: {s:.2f}" for d, s in sims.items()))
    print(f"PE[p+3] is a rotation of PE[p]: max error {rotation_error(table, 3):.1e}")
    print(f"wrote {save_heatmap(table, out_dir / 'sinusoidal_positions.png')}")


def save_heatmap(table: torch.Tensor, path: Path) -> Path:
    """Draws the position table as a diverging heatmap (blue -1, gray 0, red +1).

    Args:
        table: ``(positions, dim)`` values in [-1, 1].
        path: Destination PNG; its folder is created.

    Returns:
        The written path.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(7, 5), dpi=110, layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(table.numpy(), cmap=LinearSegmentedColormap.from_list("div", DIVERGING),
                      vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xlabel("dimension (pairs: sin, cos; frequency falls to the right)")
    ax.set_ylabel("position")
    ax.set_title("Sinusoidal position encoding, 64 positions x 64 dimensions", fontsize=10)
    fig.colorbar(image, ax=ax, label="value")
    fig.savefig(path)
    return path


def main() -> None:
    """Runs the three demonstrations."""
    args = size_parser(__doc__.splitlines()[0]).parse_args()
    show_embeddings(pick_device(args.device))
    show_sinusoidal(RUNS / args.size / "foundations")


if __name__ == "__main__":
    main()
