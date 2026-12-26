"""Rotary position embeddings (RoPE): pure functions, no learned parameters."""

import torch


def compute_rope_params(head_dim: int, theta_base: float = 10_000, context_length: int = 4096,
                        dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputes the cosine and sine tables for every position.

    Args:
        head_dim: Size of one attention head; must be even.
        theta_base: RoPE base (10,000 for Gemma's local layers, 1,000,000 for its global ones).
        context_length: Number of positions to precompute.
        dtype: Dtype of the position and frequency arithmetic.

    Returns:
        ``(cos, sin)``, each of shape ``(context_length, head_dim)``.

    Raises:
        AssertionError: If ``head_dim`` is odd.
    """
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    # Compute the inverse frequencies
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))

    # Generate position indices
    positions = torch.arange(context_length, dtype=dtype)

    # Compute the angles
    angles = positions[:, None] * inv_freq[None, :]  # Shape: (context_length, head_dim // 2)

    # Expand angles to match the head_dim
    angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)

    # Precompute sine and cosine
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotates queries or keys by their position.

    Args:
        x: Queries or keys of shape ``(B, num_heads, T, head_dim)``.
        cos: Cosine table of shape ``(context_length, head_dim)`` from ``compute_rope_params``.
        sin: Sine table of the same shape.

    Returns:
        The rotated tensor, same shape and dtype as ``x``.

    Raises:
        AssertionError: If ``head_dim`` is odd.
    """
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    # Split x into first half and second half
    x1 = x[..., : head_dim // 2]  # First half
    x2 = x[..., head_dim // 2 :]  # Second half

    # Adjust sin and cos shapes
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, seq_len, head_dim)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    # It's ok to use lower-precision after applying cos and sin rotation
    return x_rotated.to(dtype=x.dtype)
