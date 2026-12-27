"""PNG figures of captured attention: per-head heatmaps and a local-vs-global comparison.

Uses matplotlib's object API (``Figure``) without ``pyplot``, so nothing depends on a display or on
global plotting state. Weights are a magnitude, so they use one blue ramp, white (0) to dark (1).
"""

from __future__ import annotations

import os
from pathlib import Path

from analysis.attention import LayerAttention, mean_attention_distance

RAMP = ("#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e")   # sequential blue, light -> dark
LOCAL_COLOR, GLOBAL_COLOR = "#257de0", "#f47230"                           # categorical slots 1 and 2
TEXT, MUTED = "#191919", "#666666"
MAX_LABELLED_TOKENS = 48            # beyond this, token tick labels would overlap
COMPARISON_FILE = "local_vs_global.png"


def _figure(width: float, height: float):
    """A blank figure of the given size in inches."""
    from matplotlib.figure import Figure
    return Figure(figsize=(width, height), dpi=110, layout="constrained")


def _cmap():
    """The sequential colour map of the heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("attention", RAMP)


def _heatmap(ax, weights, tokens: list[str], title: str):
    """Draws one ``(T, T)`` map with query rows and key columns; returns the image for a colour bar."""
    image = ax.imshow(weights.numpy(), cmap=_cmap(), vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(title, color=TEXT, fontsize=9)
    ax.set_xlabel("key (attended to)", color=MUTED, fontsize=8)
    ax.set_ylabel("query", color=MUTED, fontsize=8)
    if len(tokens) <= MAX_LABELLED_TOKENS:
        ticks = range(len(tokens))
        ax.set_xticks(ticks, tokens, rotation=90, fontsize=6, color=MUTED)
        ax.set_yticks(ticks, tokens, fontsize=6, color=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def save_layer_heatmaps(layer_map: LayerAttention, tokens: list[str], path: str | os.PathLike) -> Path:
    """One figure with a heatmap per head of one layer (first sequence of the batch).

    Args:
        layer_map: The layer's attention.
        tokens: One label per position.
        path: Destination PNG.

    Returns:
        The written path.
    """
    n_heads = layer_map.weights.size(1)
    side = 2.2 + 0.09 * len(tokens)
    fig = _figure(side * n_heads + 0.8, side + 0.6)
    axes = fig.subplots(1, n_heads, squeeze=False)[0]
    image = None
    for head, ax in enumerate(axes):
        image = _heatmap(ax, layer_map.weights[0, head], tokens, f"head {head}")
    fig.colorbar(image, ax=list(axes), shrink=0.8, label="attention weight")
    window = f", window {layer_map.window}" if layer_map.is_local else ""
    fig.suptitle(f"Layer {layer_map.layer}: {layer_map.attn_type}{window}", color=TEXT)
    fig.savefig(path)
    return Path(path)


def _distance_bars(ax, maps: list[LayerAttention]) -> None:
    """Bar per layer of the mean attention distance, coloured local / global, with the window marked."""
    for kind, color, label in ((True, LOCAL_COLOR, "sliding (local)"), (False, GLOBAL_COLOR, "full (global)")):
        chosen = [m for m in maps if m.is_local == kind]
        ax.bar([m.layer for m in chosen], [mean_attention_distance(m) for m in chosen], width=0.7,
               color=color, label=label)
    windows = {m.window for m in maps if m.is_local}
    for window in windows:
        ax.axhline(window, color=MUTED, linestyle="--", linewidth=1, label=f"sliding window = {window}")
    tallest = max([*windows, *(mean_attention_distance(m) for m in maps)])
    ax.set_ylim(0, tallest * 1.4)                      # headroom so the legend never covers a bar or the line
    ax.set_xlabel("layer", color=MUTED)
    ax.set_ylabel("mean attention distance (tokens)", color=MUTED)
    ax.set_title("How far back each layer looks", color=TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)


def save_local_vs_global(maps: list[LayerAttention], tokens: list[str], path: str | os.PathLike) -> Path:
    """Head-averaged maps of the first local and first global layer, and every layer's attention distance.

    Args:
        maps: Output of ``capture_attention``.
        tokens: One label per position.
        path: Destination PNG.

    Returns:
        The written path.
    """
    firsts = [next((m for m in maps if m.is_local == kind), None) for kind in (True, False)]
    shown = [m for m in firsts if m is not None]
    side = 2.6 + 0.09 * len(tokens)
    fig = _figure(side * len(shown) + 5.5, side + 0.6)
    axes = fig.subplots(1, len(shown) + 1, squeeze=False)[0]
    images = [_heatmap(ax, m.weights[0].mean(0), tokens, f"layer {m.layer} ({m.attn_type}), mean of heads")
              for ax, m in zip(axes, shown, strict=False)]
    if images:
        fig.colorbar(images[-1], ax=list(axes[:-1]), shrink=0.8, label="attention weight")
    _distance_bars(axes[-1], maps)
    fig.suptitle("Local (sliding-window) vs global (full) attention", color=TEXT)
    fig.savefig(path)
    return Path(path)


def save_attention_figures(maps: list[LayerAttention], tokens: list[str], out_dir: str | os.PathLike,
                           layers: list[int] | None = None) -> list[Path]:
    """Writes ``layerNN_<type>.png`` for every (or every chosen) layer and ``local_vs_global.png``.

    Args:
        maps: Output of ``capture_attention``.
        tokens: One label per position.
        out_dir: Directory for the PNGs (created if needed).
        layers: Only draw per-head heatmaps for these layer indices (``None`` = all).

    Returns:
        The written paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = [m for m in maps if layers is None or m.layer in layers]
    written = [save_layer_heatmaps(m, tokens, out_dir / f"{m.name}.png") for m in chosen]
    return written + [save_local_vs_global(maps, tokens, out_dir / COMPARISON_FILE)]


def token_labels(enc, ids: list[int]) -> list[str]:
    """Readable tick labels: each token decoded on its own, with line breaks and spaces made visible.

    Args:
        enc: The GPT-2 tokenizer.
        ids: Token ids.

    Returns:
        One label per id.
    """
    return [enc.decode([i]).replace("\n", "\\n").replace(" ", "·") for i in ids]
