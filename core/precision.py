"""The ``"precision"`` config key: how weights, gradients and optimizer states are stored.

``"autocast"`` (default, unchanged)
    float32 weights, gradients and AdamW states; forward passes under bf16 autocast on a GPU.
``"bf16_master"`` (the recipe taught in Stanford CS336, Language Modeling from Scratch;
    Micikevicius et al. 2017, "Mixed Precision Training")
    bfloat16 weights, activations and gradients; the optimizer keeps a float32 master copy of every
    weight and float32 AdamW states (``core/master_weights.py: MasterWeightOptimizer``).
``"bf16_pure"`` (a demonstration of what goes wrong; do not train with it)
    bfloat16 weights and no master copy: AdamW updates the bf16 weights directly, so updates smaller
    than half a bf16 step round away (the freeze of FIXES.md section 1).

Every stage reads the key with ``check_precision`` (pre-training in ``TrainingConfig``, the alignment
stages in ``alignment.cli.load_stage``) and hands it to ``core.runtime.Runtime``, which builds the
optimizer with ``build_optimizer``. The training loops then call the same methods in every mode:
``zero_grad``, ``backward``, ``clip_grad_norm_(optimizer, params, max_norm)``, ``step``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.optim import Optimizer

from core.master_weights import MasterWeightOptimizer, OptimizerFactory

PRECISION_KEY = "precision"
DEFAULT_PRECISION = "autocast"
BF16_MASTER = "bf16_master"
BF16_PURE = "bf16_pure"
PRECISIONS = (DEFAULT_PRECISION, BF16_MASTER, BF16_PURE)


def check_precision(precision: Any) -> str:
    """Validates a ``"precision"`` value.

    Args:
        precision: The configured value.

    Returns:
        The value, unchanged.

    Raises:
        ValueError: If it is not one of ``PRECISIONS``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    return precision


def precision_from_config(cfg: Mapping[str, Any]) -> str:
    """The validated ``"precision"`` of a stage config (``"autocast"`` when the key is absent).

    Args:
        cfg: A stage config dict.

    Returns:
        One of ``PRECISIONS``.

    Raises:
        ValueError: If the value is invalid.
    """
    return check_precision(cfg.get(PRECISION_KEY, DEFAULT_PRECISION))


def uses_bf16_weights(precision: str) -> bool:
    """Whether the mode stores the model's weights in bfloat16.

    Args:
        precision: One of ``PRECISIONS``.

    Returns:
        ``True`` for ``"bf16_master"`` and ``"bf16_pure"``.
    """
    return check_precision(precision) != DEFAULT_PRECISION


def param_dtype_for(precision: str, autocast_param_dtype: torch.dtype) -> torch.dtype:
    """Dtype of the stored weights in a mode.

    Args:
        precision: One of ``PRECISIONS``.
        autocast_param_dtype: The weights' dtype in ``"autocast"`` mode (``ptdtype``, float32 by default).

    Returns:
        ``torch.bfloat16`` for the bf16 modes, else ``autocast_param_dtype``.
    """
    return torch.bfloat16 if uses_bf16_weights(precision) else autocast_param_dtype


def build_optimizer(precision: str, params: Iterable, factory: OptimizerFactory) -> Optimizer:
    """The optimizer of a mode.

    Args:
        precision: One of ``PRECISIONS``.
        params: Parameters or parameter groups.
        factory: Builds a torch optimizer from them, e.g. ``functools.partial(torch.optim.AdamW, lr=...)``.

    Returns:
        ``MasterWeightOptimizer`` around ``factory`` for ``"bf16_master"``, else ``factory(params)``.
    """
    if check_precision(precision) == BF16_MASTER:
        return MasterWeightOptimizer(params, factory)
    return factory(params)


def clip_grad_norm_(optimizer: Optimizer | None, params: Iterable[torch.Tensor], max_norm: float) -> torch.Tensor:
    """Gradient clipping for any mode: on the fp32 master gradients when the optimizer keeps them.

    Args:
        optimizer: The optimizer that will apply the gradients (``None``: a plain clip).
        params: Model parameters to clip together.
        max_norm: Maximum total L2 norm.

    Returns:
        The total norm before clipping.
    """
    if isinstance(optimizer, MasterWeightOptimizer):
        return optimizer.clip_grad_norm_(max_norm, params)
    return torch.nn.utils.clip_grad_norm_(params, max_norm)


@dataclass(frozen=True)
class BytesPerParameter:
    """Training memory per model parameter, without activations.

    Attributes:
        weight: The stored weight.
        grad: Its gradient.
        master: The fp32 master copy (``bf16_master`` only).
        adam_m: AdamW's first moment (PyTorch keeps it in the dtype of the tensor it updates).
        adam_v: AdamW's second moment (same dtype).
    """

    weight: int
    grad: int
    master: int
    adam_m: int
    adam_v: int

    @property
    def total(self) -> int:
        """Sum of all parts, in bytes."""
        return self.weight + self.grad + self.master + self.adam_m + self.adam_v


# bf16_master holds a transient fp32 gradient copy (4 more bytes) only while an update runs.
BYTES_PER_PARAMETER = {
    DEFAULT_PRECISION: BytesPerParameter(weight=4, grad=4, master=0, adam_m=4, adam_v=4),
    BF16_MASTER: BytesPerParameter(weight=2, grad=2, master=4, adam_m=4, adam_v=4),
    BF16_PURE: BytesPerParameter(weight=2, grad=2, master=0, adam_m=2, adam_v=2),
}


def measured_bytes_per_parameter(params: Iterable[torch.Tensor], optimizer: Optimizer) -> float:
    """Bytes actually held per parameter: weights, gradients, optimizer states and masters.

    Scalar optimizer entries (AdamW's ``step`` counter) are not per-parameter memory and are skipped.

    Args:
        params: The model's parameters.
        optimizer: Their optimizer.

    Returns:
        Total bytes divided by the number of parameters.
    """
    params = list(params)
    tensors = [t for p in params for t in (p, p.grad) if t is not None]
    tensors += [t for state in optimizer.state.values() for t in state.values()
                if isinstance(t, torch.Tensor) and t.dim() > 0]
    total = sum(t.numel() * t.element_size() for t in tensors)
    if isinstance(optimizer, MasterWeightOptimizer):
        total += optimizer.extra_bytes()
    return total / sum(p.numel() for p in params)
