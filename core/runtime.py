"""Device and precision for every stage: CUDA, then the Apple GPU (mps), then the CPU.

By default (``"precision": "autocast"``) the weights stay float32 and on a GPU the forward passes run
under bf16 autocast (FIXES.md sections 1 and 4). ``"bf16_master"`` stores the weights in bfloat16 with
a float32 master copy in the optimizer; ``"bf16_pure"`` drops the master copy (see ``core/precision.py``).
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch

from torch.optim import Optimizer

from core.config import DTYPES
from core.master_weights import OptimizerFactory
from core.precision import BF16_MASTER, DEFAULT_PRECISION, build_optimizer, check_precision, uses_bf16_weights

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def select_device_and_dtype(config_device: str, config_dtype: str, cuda: bool, cuda_bf16: bool,
                            mps: bool) -> tuple[str, str]:
    """Picks the device and the autocast dtype from what the machine offers.

    Pure function (no hardware queries), so the policy is easy to test.

    Args:
        config_device: The CUDA device to use when CUDA is available (e.g. ``"cuda"``).
        config_dtype: The autocast dtype to use on CUDA when it supports bfloat16.
        cuda: Whether a CUDA GPU is available.
        cuda_bf16: Whether that GPU supports bfloat16.
        mps: Whether an Apple-silicon GPU is available.

    Returns:
        ``(device, dtype name)``: CUDA with ``config_dtype`` (``"float16"`` without bf16 support,
        which needs a GradScaler), else ``("mps", "bfloat16")``, else ``("cpu", "float32")``.
    """
    if cuda:
        return config_device, (config_dtype if cuda_bf16 else "float16")
    if mps:
        return "mps", "bfloat16"
    return "cpu", "float32"


def _available_backends(requested: str) -> tuple[bool, bool]:
    """``(use_cuda, use_mps)`` for a ``--device`` choice, checking that a forced device exists.

    Raises:
        SystemExit: If ``cuda`` or ``mps`` is requested but not available.
        ValueError: If ``requested`` is not one of ``DEVICE_CHOICES``.
    """
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {requested!r}")
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if requested == "cuda" and not cuda:
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if requested == "mps" and not mps:
        raise SystemExit("--device mps requested but torch.backends.mps.is_available() is False")
    use = {"auto": (cuda, mps), "cuda": (True, False), "mps": (False, True), "cpu": (False, False)}
    return use[requested]


@dataclass(frozen=True)
class Runtime:
    """Where and in which precision a stage runs.

    Attributes:
        device: ``"cuda"`` (or ``"cuda:N"``), ``"mps"`` or ``"cpu"``.
        dtype: Autocast dtype name: ``"bfloat16"`` on GPUs, ``"float16"`` on CUDA GPUs without bf16
            (pre-training only, with a GradScaler), ``"float32"`` (no autocast) on the CPU. Always
            ``"bfloat16"`` in the bf16 precision modes.
        param_dtype: Dtype of the stored weights, float32 unless a config says otherwise (bfloat16 in
            the bf16 precision modes).
        precision: ``"autocast"`` (default), ``"bf16_master"`` or ``"bf16_pure"`` (``core/precision.py``).
    """

    device: str
    dtype: str
    param_dtype: torch.dtype = torch.float32
    precision: str = DEFAULT_PRECISION

    @classmethod
    def resolve(cls, requested: str = "auto", config_device: str = "cuda", config_dtype: str = "bfloat16",
                allow_float16: bool = False, param_dtype: torch.dtype = torch.float32,
                precision: str = DEFAULT_PRECISION) -> Runtime:
        """Builds the runtime for this machine.

        Args:
            requested: ``--device`` choice: ``"auto"``, ``"cuda"``, ``"mps"`` or ``"cpu"``.
            config_device: CUDA device name to use when CUDA is picked.
            config_dtype: Autocast dtype on CUDA when bf16 is supported.
            allow_float16: Keep float16 autocast on CUDA GPUs without bf16 (pre-training, which has a
                GradScaler). The alignment stages have no GradScaler and fall back to float32.
            param_dtype: Dtype of the stored weights in ``"autocast"`` mode.
            precision: ``"autocast"``, ``"bf16_master"`` or ``"bf16_pure"``; the bf16 modes store the
                weights in bfloat16 and compute in bfloat16 on every device (no GradScaler).

        Returns:
            The resolved ``Runtime``.

        Raises:
            SystemExit: If a forced device is not available, or a bf16 mode runs on a CUDA GPU
                without bfloat16 support.
            ValueError: If ``precision`` is unknown.
        """
        check_precision(precision)
        cuda, mps = _available_backends(requested)
        cuda_bf16 = cuda and torch.cuda.is_bf16_supported()
        device, dtype = select_device_and_dtype(config_device, config_dtype, cuda=cuda, cuda_bf16=cuda_bf16, mps=mps)
        if uses_bf16_weights(precision):
            if cuda and not cuda_bf16:
                raise SystemExit(f"precision {precision!r} needs bfloat16, which this CUDA GPU does not support; "
                                 f"use \"precision\": \"{DEFAULT_PRECISION}\"")
            return cls(device=device, dtype="bfloat16", param_dtype=torch.bfloat16, precision=precision)
        if dtype == "float16" and not allow_float16:
            dtype = "float32"
        return cls(device=device, dtype=dtype, param_dtype=param_dtype)

    @property
    def device_type(self) -> str:
        """The device kind without an index (``"cuda:1"`` -> ``"cuda"``), as autocast expects."""
        return self.device.split(":")[0]

    @property
    def uses_grad_scaler(self) -> bool:
        """Whether gradients need loss scaling (float16 autocast only)."""
        return self.dtype == "float16"

    def autocast(self) -> AbstractContextManager:
        """A context manager to wrap forward passes in: autocast on GPUs, a no-op on the CPU or in float32.

        In the bf16 precision modes this is bf16 autocast on every device, the CPU included, so
        softmax, log-softmax and the losses still run in float32 where autocast promotes them.

        Returns:
            ``torch.autocast`` for a GPU with a 16-bit dtype (or any device in a bf16 mode), otherwise
            ``nullcontext()``.
        """
        if uses_bf16_weights(self.precision):
            return torch.autocast(device_type=self.device_type, dtype=torch.bfloat16)
        if self.dtype == "float32" or self.device_type == "cpu":
            return nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=DTYPES[self.dtype])

    def describe(self) -> str:
        """The line the alignment scripts print at start-up.

        Returns:
            ``"[runtime] device=<device> dtype=<dtype> (weights float32)"`` in the default mode, else the
            line with ``precision=<mode>`` and where the float32 copy of the weights lives (if anywhere).
        """
        if not uses_bf16_weights(self.precision):
            return f"[runtime] device={self.device} dtype={self.dtype} (weights float32)"
        master = ("float32 master copy in the optimizer" if self.precision == BF16_MASTER
                  else "no float32 master copy: small updates round away")
        return (f"[runtime] device={self.device} dtype={self.dtype} precision={self.precision} "
                f"(weights bfloat16, {master})")

    def build_optimizer(self, params: Iterable, factory: OptimizerFactory) -> Optimizer:
        """The optimizer for this precision (``core/precision.py: build_optimizer``).

        Args:
            params: Parameters or parameter groups.
            factory: Builds the torch optimizer, e.g. ``functools.partial(torch.optim.AdamW, lr=...)``.

        Returns:
            A ``MasterWeightOptimizer`` in ``"bf16_master"`` mode, else ``factory(params)``.
        """
        return build_optimizer(self.precision, params, factory)


def seed_everything(seed: int) -> None:
    """Seeds Python's and PyTorch's random number generators.

    Args:
        seed: The seed.
    """
    random.seed(seed)
    torch.manual_seed(seed)
