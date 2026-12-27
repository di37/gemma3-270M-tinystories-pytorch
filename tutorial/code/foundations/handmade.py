"""The hand-built transformer pieces of the foundations chapter, in plain PyTorch (no project model code).

Every function is a few lines of tensor arithmetic, written to be read next to the chapter's formulas.
The foundations scripts import them, and the architecture chapter's ``check_against_foundations.py``
feeds them Gemma's own weights to show that ``Gemma3Model`` computes the same thing.

Conventions:
    * Weights multiply from the right: ``y = x @ W`` with ``W`` of shape ``(d_in, d_out)``. A PyTorch
      ``nn.Linear`` stores the transpose, so its matrix enters as ``linear.weight.T``.
    * A mask is boolean with ``True`` = blocked (the query may NOT attend that key), as in the project.

Import from a foundations script (its own folder is on ``sys.path``)::

    from handmade import attention, causal_mask
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

QKTransform = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def softmax(scores: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dimension, written out (the max is subtracted so ``exp`` cannot overflow).

    Args:
        scores: Any tensor; ``-inf`` entries get weight 0.

    Returns:
        Non-negative weights of the same shape that sum to 1 along the last dimension.
    """
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    exps = torch.exp(shifted)
    return exps / exps.sum(dim=-1, keepdim=True)


def causal_mask(seq_len: int, window: int | None = None, device: torch.device | str | None = None) -> torch.Tensor:
    """The causal mask: query ``i`` may not see key ``j > i`` (nor ``i - j >= window`` with a window).

    Args:
        seq_len: Number of positions ``T``.
        window: Sliding-window size, or ``None`` for plain causal attention.
        device: Device of the mask.

    Returns:
        Boolean ``(T, T)`` tensor, ``True`` where attention is blocked.
    """
    i = torch.arange(seq_len, device=device)[:, None]
    j = torch.arange(seq_len, device=device)[None, :]
    blocked = j > i
    return blocked if window is None else blocked | (i - j >= window)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None,
              scale: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention: ``softmax(q k^T * scale + mask) v``.

    Args:
        q: Queries ``(..., T, d)``.
        k: Keys ``(..., S, d)``.
        v: Values ``(..., S, d_v)``.
        mask: Boolean ``(T, S)``, ``True`` = blocked; ``None`` lets every query see every key.
        scale: Multiplies the scores; ``None`` means ``1 / sqrt(d)``.

    Returns:
        ``(output (..., T, d_v), weights (..., T, S))``.
    """
    scale = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = softmax(scores)
    return weights @ v, weights


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Cuts the last dimension into heads: ``(B, T, n_heads * d_head)`` -> ``(B, n_heads, T, d_head)``.

    Args:
        x: Projected queries, keys or values.
        n_heads: Number of heads.

    Returns:
        The heads as a new tensor view.
    """
    b, t, width = x.shape
    return x.view(b, t, n_heads, width // n_heads).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """Concatenates the heads again: ``(B, n_heads, T, d_head)`` -> ``(B, T, n_heads * d_head)``.

    Args:
        x: Per-head outputs.

    Returns:
        The heads side by side along the last dimension.
    """
    b, n_heads, t, d_head = x.shape
    return x.transpose(1, 2).reshape(b, t, n_heads * d_head)


def multi_head_attention(x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor,
                         w_o: torch.Tensor, n_heads: int, n_kv_heads: int | None = None,
                         mask: torch.Tensor | None = None, scale: float | None = None,
                         qk_transform: QKTransform | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-head attention, with grouped-query sharing of keys and values when ``n_kv_heads < n_heads``.

    Args:
        x: Input ``(B, T, d_model)``.
        w_q: Query weights ``(d_model, n_heads * d_head)``.
        w_k: Key weights ``(d_model, n_kv_heads * d_head)``.
        w_v: Value weights ``(d_model, n_kv_heads * d_head)``.
        w_o: Output projection ``(n_heads * d_head, d_model)``.
        n_heads: Query heads.
        n_kv_heads: Key/value heads (must divide ``n_heads``); ``None`` = ``n_heads`` (plain multi-head).
            1 is multi-query attention.
        mask: Boolean ``(T, T)``, ``True`` = blocked.
        scale: Score scale; ``None`` = ``1 / sqrt(d_head)``.
        qk_transform: Optional function applied to the split queries and keys before the scores (the
            architecture chapter passes Gemma's QK-norm and RoPE here).

    Returns:
        ``(output (B, T, d_model), weights (B, n_heads, T, T))``.
    """
    n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
    q = split_heads(x @ w_q, n_heads)
    k = split_heads(x @ w_k, n_kv_heads)
    v = split_heads(x @ w_v, n_kv_heads)
    if qk_transform is not None:
        q, k = qk_transform(q, k)
    group = n_heads // n_kv_heads                   # query heads that share one key/value head
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    out, weights = attention(q, k, v, mask, scale)
    return merge_heads(out) @ w_o, weights


def layer_norm(x: torch.Tensor, gain: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm: subtract the mean, divide by the standard deviation, then scale and shift.

    Args:
        x: Input ``(..., d)``.
        gain: Per-channel scale ``(d,)``.
        bias: Per-channel shift ``(d,)``.
        eps: Added to the variance.

    Returns:
        The normalised tensor, same shape.
    """
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps) * gain + bias


def rms_norm(x: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm: divide by the root mean square (no mean subtracted, no shift), then scale.

    Args:
        x: Input ``(..., d)``.
        gain: Per-channel scale ``(d,)``.
        eps: Added to the mean square.

    Returns:
        The normalised tensor, same shape.
    """
    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gain


def gelu(x: torch.Tensor, approximate: bool = False) -> torch.Tensor:
    """GELU, ``x * Phi(x)``: exact with the error function, or the tanh approximation Gemma uses.

    Args:
        x: Any tensor.
        approximate: Use ``0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))``.

    Returns:
        GELU of ``x``.
    """
    if approximate:
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def feed_forward(x: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """The classic transformer MLP: widen, GELU, narrow.

    Args:
        x: Input ``(..., d_model)``.
        w_up: ``(d_model, d_hidden)``.
        w_down: ``(d_hidden, d_model)``.

    Returns:
        Output ``(..., d_model)``.
    """
    return gelu(x @ w_up) @ w_down


def gated_feed_forward(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
                       approximate: bool = True) -> torch.Tensor:
    """The gated MLP (GeGLU): a GELU "gate" branch times a linear "up" branch, then narrow.

    Args:
        x: Input ``(..., d_model)``.
        w_gate: ``(d_model, d_hidden)``, the branch that goes through GELU.
        w_up: ``(d_model, d_hidden)``, the linear branch.
        w_down: ``(d_hidden, d_model)``.
        approximate: Use the tanh GELU (Gemma does).

    Returns:
        Output ``(..., d_model)``.
    """
    return (gelu(x @ w_gate, approximate) * (x @ w_up)) @ w_down
