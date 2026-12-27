"""Key/value caches for incremental decoding: one cache object per layer, one ``ModelCache`` per batch.

Training never uses these; they make ``Gemma3Model.forward_step`` / ``generate(use_cache=True)`` and the
batched alignment sampler run each new token through the model once instead of re-running the prefix.

Slots and positions
    Every token fed to a cached model gets a *slot*: 0, 1, 2, ... in the order it was fed, the same for
    every row. A row may be left-padded by ``offset`` slots, so its RoPE *position* is ``slot - offset``
    (the first real token is position 0, exactly as in the uncached model). Padding slots are hidden from
    every other query by the mask; each padding token may only see itself, which keeps its softmax finite.

What a layer keeps
    * ``KVCache`` (full-attention layers): every key and value.
    * ``RollingKVCache`` (sliding-window layers): the last ``window`` entries, so it never holds more
      than ``sliding_window`` keys; a query at slot ``q`` sees the keys with ``q - k < window``, the same
      rule as the uncached ``mask_local``.

    Both store the ``n_kv_groups`` key/value heads, not the ``n_heads`` copies attention expands them to,
    so multi-query attention (Gemma 3 270M: one key/value head) needs ``n_heads`` times less memory.

Keys are cached *after* QK-norm and RoPE, rotated at their absolute position, and never rotated again.

Attention sinks (StreamingLLM-style, ``num_sink_tokens = S > 0``)
    The first ``S`` slots are pinned in every rolling cache and stay visible to every later query. In
    streaming mode the full-attention layers get a ``RollingKVCache`` too, with ``window =
    context_length - S``, so memory stays bounded however long the stream runs. Position scheme: keys
    keep the absolute position they were written at, so a query's distance to its recent keys stays
    within what the model was trained on (``< window``), while its distance to the sinks keeps growing.
    Past ``context_length`` the RoPE rows are computed from the RoPE formula instead of read from the
    table. (StreamingLLM proper re-numbers positions inside the cache; that needs un-rotated keys.)
    Sinks are about positions, so they need unpadded rows (all ``offsets`` zero).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from core.config import DTYPES

SLIDING = "sliding_attention"


@dataclass(frozen=True)
class KVCache:
    """Keys and values of one full-attention layer; ``append`` returns a new cache.

    Attributes:
        keys: ``(B, n_kv_groups, S, head_dim)`` rotated keys, or ``None`` before the first append.
        values: ``(B, n_kv_groups, S, head_dim)`` values, or ``None``.
        slots: ``(S,)`` long tensor, the slot of every cached entry, increasing.
    """

    keys: torch.Tensor | None
    values: torch.Tensor | None
    slots: torch.Tensor

    @property
    def size(self) -> int:
        """Number of cached entries ``S``."""
        return int(self.slots.numel())

    def working_slots(self, new_slots: torch.Tensor) -> torch.Tensor:
        """The slots attention sees during the next ``append``: the cached ones, then the new ones.

        Args:
            new_slots: ``(T,)`` slots of the tokens about to be appended.

        Returns:
            ``(S + T,)`` long tensor.
        """
        return torch.cat([self.slots, new_slots])

    def append(self, keys: torch.Tensor, values: torch.Tensor,
               slots: torch.Tensor) -> tuple[KVCache, torch.Tensor, torch.Tensor]:
        """Adds new entries.

        Args:
            keys: ``(B, n_kv_groups, T, head_dim)`` rotated keys of the new tokens.
            values: ``(B, n_kv_groups, T, head_dim)`` values of the new tokens.
            slots: ``(T,)`` their slots.

        Returns:
            ``(new cache, all keys, all values)``: the keys and values attention should use, i.e. the
            previously kept entries followed by the new ones (``(B, n_kv_groups, S + T, head_dim)``).
        """
        all_keys = keys if self.keys is None else torch.cat([self.keys, keys], dim=2)
        all_values = values if self.values is None else torch.cat([self.values, values], dim=2)
        return self._kept(all_keys, all_values, self.working_slots(slots)), all_keys, all_values

    def _kept(self, keys: torch.Tensor, values: torch.Tensor, slots: torch.Tensor) -> KVCache:
        """The cache after an append (a full-attention layer keeps everything)."""
        return replace(self, keys=keys, values=values, slots=slots)

    def _too_far(self, distance: torch.Tensor, k_slots: torch.Tensor) -> torch.Tensor | None:
        """Pairs hidden for being too far back (none for full attention)."""
        return None

    def mask(self, q_slots: torch.Tensor, k_slots: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Boolean attention mask, ``True`` = may not attend.

        Args:
            q_slots: ``(T,)`` slots of the queries.
            k_slots: ``(S,)`` slots of the keys (``working_slots``).
            offsets: ``(B,)`` left padding of every row.

        Returns:
            ``(B, 1, T, S)``: future keys, keys outside the layer's window and padding keys (except a
            padding query's own key) are ``True``.
        """
        distance = q_slots[:, None] - k_slots[None, :]
        blocked = distance < 0
        too_far = self._too_far(distance, k_slots)
        if too_far is not None:
            blocked = blocked | too_far
        padding = k_slots[None, :] < offsets[:, None]                             # (B, S)
        own = q_slots[:, None] == k_slots[None, :]                                # (T, S)
        return blocked[None, None] | (padding[:, None, None, :] & ~own[None, None])


@dataclass(frozen=True)
class RollingKVCache(KVCache):
    """Rolling buffer of one sliding-window layer: the last ``window`` entries plus optional sinks.

    Attributes:
        window: Entries kept besides the sinks; a query sees keys less than ``window`` slots back.
        num_sink_tokens: The first ``num_sink_tokens`` slots are never evicted and always visible.
    """

    window: int = 0
    num_sink_tokens: int = 0

    def __post_init__(self) -> None:
        """Rejects a window below 1 or a negative sink count.

        Raises:
            ValueError: If ``window < 1`` or ``num_sink_tokens < 0``.
        """
        if self.window < 1 or self.num_sink_tokens < 0:
            raise ValueError(f"need window >= 1 and num_sink_tokens >= 0, got {self.window}, {self.num_sink_tokens}")

    def _kept(self, keys: torch.Tensor, values: torch.Tensor, slots: torch.Tensor) -> RollingKVCache:
        """Drops everything but the sinks and the last ``window`` entries."""
        sinks, window = self.num_sink_tokens, self.window
        if slots.numel() > sinks + window:
            if sinks:
                keys = torch.cat([keys[:, :, :sinks], keys[:, :, -window:]], dim=2)
                values = torch.cat([values[:, :, :sinks], values[:, :, -window:]], dim=2)
                slots = torch.cat([slots[:sinks], slots[-window:]])
            else:                                   # views: the next append copies them anyway
                keys, values, slots = keys[:, :, -window:], values[:, :, -window:], slots[-window:]
        return replace(self, keys=keys, values=values, slots=slots)

    def _too_far(self, distance: torch.Tensor, k_slots: torch.Tensor) -> torch.Tensor:
        """Pairs at least ``window`` slots apart, except those whose key is a sink."""
        too_far = distance >= self.window
        if self.num_sink_tokens:
            too_far = too_far & (k_slots[None, :] >= self.num_sink_tokens)
        return too_far


@dataclass(frozen=True)
class ModelCache:
    """The caches of every layer plus where the next token goes.

    Attributes:
        layers: One ``KVCache`` / ``RollingKVCache`` per transformer block.
        offsets: ``(B,)`` long tensor, the left padding of every row.
        next_slot: Slot of the next token fed (= tokens fed so far, padding included).
        num_sink_tokens: Attention sinks; ``> 0`` = streaming mode (may run past ``context_length``).
    """

    layers: tuple[KVCache, ...]
    offsets: torch.Tensor
    next_slot: int = 0
    num_sink_tokens: int = 0


@dataclass(frozen=True)
class CachedStep:
    """What the layers of one attention type need for one cached forward step.

    Attributes:
        slots: ``(T,)`` slots of the new tokens.
        mask: ``(B, 1, T, S)`` boolean mask over the working slots, ``True`` = may not attend.
        cos: ``(B, 1, T, head_dim)`` RoPE cosine rows of the new tokens.
        sin: ``(B, 1, T, head_dim)`` RoPE sine rows of the new tokens.
    """

    slots: torch.Tensor
    mask: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor


def _empty_layer(attn_type: str, cfg: dict, num_sink_tokens: int, device: torch.device) -> KVCache:
    """The empty cache of one layer."""
    slots = torch.empty(0, dtype=torch.long, device=device)
    if attn_type == SLIDING:
        return RollingKVCache(None, None, slots, window=cfg["sliding_window"], num_sink_tokens=num_sink_tokens)
    if num_sink_tokens:
        return RollingKVCache(None, None, slots, window=cfg["context_length"] - num_sink_tokens,
                              num_sink_tokens=num_sink_tokens)
    return KVCache(None, None, slots)


def _check_cache_args(cfg: dict, batch_size: int, offsets: torch.Tensor, num_sink_tokens: int) -> None:
    """Raises ``ValueError`` for impossible cache arguments."""
    if not 0 <= num_sink_tokens < cfg["context_length"]:
        raise ValueError(f"num_sink_tokens must be in [0, context_length), got {num_sink_tokens}")
    if offsets.shape != (batch_size,) or bool((offsets < 0).any()):
        raise ValueError(f"offsets must be {batch_size} non-negative paddings, got {offsets.tolist()}")
    if num_sink_tokens and bool((offsets > 0).any()):
        raise ValueError("attention sinks need unpadded rows (all offsets 0)")


def new_model_cache(cfg: dict, batch_size: int, device: torch.device, offsets: torch.Tensor | None = None,
                    num_sink_tokens: int = 0) -> ModelCache:
    """An empty cache for a model built from ``cfg``.

    Args:
        cfg: Model config (``layer_types``, ``sliding_window``, ``context_length``).
        batch_size: Rows ``B``.
        device: Device of the slot bookkeeping (the model's device).
        offsets: ``(B,)`` left padding per row; ``None`` = no padding.
        num_sink_tokens: Attention sinks; ``0`` = exact Gemma 3 attention, ``> 0`` = streaming mode.

    Returns:
        A ``ModelCache`` with one empty cache per layer.

    Raises:
        ValueError: If ``num_sink_tokens`` is outside ``[0, context_length)``, ``offsets`` has the wrong
            shape or a negative entry, or sinks are combined with padding.
    """
    offsets = (torch.zeros(batch_size, dtype=torch.long, device=device) if offsets is None
               else offsets.to(device=device, dtype=torch.long))
    _check_cache_args(cfg, batch_size, offsets, num_sink_tokens)
    layers = tuple(_empty_layer(t, cfg, num_sink_tokens, device) for t in cfg["layer_types"])
    return ModelCache(layers=layers, offsets=offsets, num_sink_tokens=num_sink_tokens)


def rope_rows(cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor, max_position: int,
              theta_base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The RoPE rows of every (row, token) position.

    Inside the table the rows are read from it, so they are bit-identical to what ``apply_rope`` uses;
    past its end (streaming) they are computed with the same formula as ``compute_rope_params``.

    Args:
        cos: Cosine table ``(context_length, head_dim)``.
        sin: Sine table of the same shape.
        positions: ``(B, T)`` long positions; negative ones (padding) are clamped to 0.
        max_position: An upper bound of ``positions`` (avoids a device sync).
        theta_base: RoPE base of this table, used only past its end.

    Returns:
        ``(cos_rows, sin_rows)``, each ``(B, 1, T, head_dim)``.
    """
    positions = positions.clamp(min=0)
    if max_position < cos.size(0):
        return cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)
    head_dim = cos.size(1)
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32,
                                                  device=cos.device)[: head_dim // 2] / head_dim))
    angles = positions.to(torch.float32)[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles).unsqueeze(1), torch.sin(angles).unsqueeze(1)


def apply_rope_rows(x: torch.Tensor, cos_rows: torch.Tensor, sin_rows: torch.Tensor) -> torch.Tensor:
    """``apply_rope`` with per-row positions: the same arithmetic, broadcast over heads.

    Args:
        x: Queries or keys ``(B, heads, T, head_dim)``.
        cos_rows: ``(B, 1, T, head_dim)`` from ``rope_rows``.
        sin_rows: ``(B, 1, T, head_dim)`` from ``rope_rows``.

    Returns:
        The rotated tensor, same shape and dtype as ``x``.
    """
    half = x.size(-1) // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return ((x * cos_rows) + (rotated * sin_rows)).to(dtype=x.dtype)


def _bytes_per_value(cfg: dict, bytes_per_value: int | None) -> int:
    """Element size: the argument, else the config's dtype (a name or a ``torch.dtype``)."""
    if bytes_per_value is not None:
        return bytes_per_value
    dtype = cfg["dtype"]
    dtype = DTYPES[dtype] if isinstance(dtype, str) else dtype
    return torch.empty(0, dtype=dtype).element_size()


def kv_cache_bytes(cfg: dict, batch_size: int, seq_len: int, bytes_per_value: int | None = None,
                   num_sink_tokens: int = 0) -> dict[str, int]:
    """Bytes the caches hold after ``seq_len`` tokens (keys + values; slot bookkeeping ignored).

    Every cached token costs ``2 * n_kv_groups * head_dim * bytes_per_value`` per layer and row. A
    sliding-window layer holds ``min(seq_len, sliding_window + sinks)`` tokens; a full-attention layer
    holds ``seq_len`` (``min(seq_len, context_length)`` with sinks).

    Args:
        cfg: Model config (``n_kv_groups``, ``head_dim``, ``sliding_window``, ``context_length``,
            ``layer_types``, ``dtype``).
        batch_size: Rows ``B``.
        seq_len: Tokens fed so far.
        bytes_per_value: Element size; ``None`` = from ``cfg["dtype"]``.
        num_sink_tokens: Attention sinks (streaming mode when ``> 0``).

    Returns:
        ``{"local", "global", "total", "all_global"}``; ``all_global`` is what a cache without the
        rolling buffer (every layer keeping every token) would hold.

    Raises:
        ValueError: If ``seq_len`` or ``batch_size`` is not positive.
    """
    if seq_len <= 0 or batch_size <= 0:
        raise ValueError(f"seq_len and batch_size must be positive, got {seq_len} and {batch_size}")
    per_token = 2 * batch_size * cfg["n_kv_groups"] * cfg["head_dim"] * _bytes_per_value(cfg, bytes_per_value)
    n_local = sum(t == SLIDING for t in cfg["layer_types"])
    n_global = len(cfg["layer_types"]) - n_local
    local_tokens = min(seq_len, cfg["sliding_window"] + num_sink_tokens)
    global_tokens = min(seq_len, cfg["context_length"]) if num_sink_tokens else seq_len
    out = {"local": n_local * local_tokens * per_token, "global": n_global * global_tokens * per_token}
    return {**out, "total": out["local"] + out["global"], "all_global": (n_local + n_global) * seq_len * per_token}
