"""``MasterWeightOptimizer``: mixed precision as taught in Stanford CS336, Language Modeling from Scratch.

The course cites Micikevicius et al. 2017, "Mixed Precision Training".

The model stores its weights in bfloat16, so the forward and backward passes and the gradients are
bf16. The optimizer owns a float32 *master copy* of every bf16 weight and float32 optimizer states.
Each update::

    bf16 grads --copy--> fp32 master grads --clip--> inner optimizer step on the fp32 masters
    fp32 masters --round--> bf16 weights

An update of 1e-4 on a weight near 1.0 is far below bf16's resolution there (0.0039 to 0.0078), so
updating the bf16 weights directly rounds it away (FIXES.md section 1). The fp32 master accumulates it,
and the bf16 weight moves once the accumulated change crosses a bf16 step.

Parameters that are already float32 (the small reward and value heads) are their own master: they are
updated in place, with no copy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch.optim import Optimizer

MASTER_DTYPE = torch.float32
STATE_KEYS = {"inner", "master_weights"}

OptimizerFactory = Callable[[list[dict[str, Any]]], Optimizer]


def _param_groups(params: Iterable) -> list[dict[str, Any]]:
    """Parameters or parameter groups -> new group dicts with a ``list`` of parameters each.

    Raises:
        ValueError: If there are no parameters.
    """
    items = list(params)
    if not items:
        raise ValueError("MasterWeightOptimizer got an empty parameter list")
    if isinstance(items[0], dict):
        return [{**group, "params": list(group["params"])} for group in items]
    return [{"params": items}]


def _master_of(param: torch.Tensor) -> torch.Tensor:
    """The fp32 master of a weight: the weight itself if it is fp32, else a new fp32 copy."""
    if param.dtype == MASTER_DTYPE:
        return param
    return param.detach().to(MASTER_DTYPE, copy=True).requires_grad_(param.requires_grad)


class MasterWeightOptimizer(Optimizer):
    """Wraps any optimizer so it updates fp32 master copies of low-precision (bf16) weights.

    It is a ``torch.optim.Optimizer``: ``param_groups`` and ``state`` are the inner optimizer's, so
    learning-rate schedulers (``LinearLR``, ``CosineAnnealingLR``, ``SequentialLR``) work unchanged.
    Gradients are copied to the masters once per update, by ``clip_grad_norm_`` or ``step``, whichever
    comes first; call ``zero_grad`` before the next backward pass.

    Attributes:
        inner: The wrapped optimizer, built over the fp32 masters.
    """

    def __init__(self, params: Iterable, factory: OptimizerFactory) -> None:
        """Creates the fp32 masters and the inner optimizer over them.

        Args:
            params: Model parameters or parameter groups (as for any torch optimizer), on their
                final device or not yet (the masters follow the weights to their device).
            factory: Builds the inner optimizer from parameter groups, e.g.
                ``functools.partial(torch.optim.AdamW, lr=1e-4)``.

        Raises:
            ValueError: If there are no parameters.
        """
        groups = _param_groups(params)
        self._model_params = [p for group in groups for p in group["params"]]
        masters = [[_master_of(p) for p in group["params"]] for group in groups]
        self._masters = [m for group in masters for m in group]
        self._master_by_param = {id(p): m for p, m in zip(self._model_params, self._masters, strict=True)}
        self.inner = factory([{**group, "params": ms} for group, ms in zip(groups, masters, strict=True)])
        super().__init__(self.inner.param_groups, self.inner.defaults)
        self._share_inner_state()
        self._grads_on_masters = False

    def _share_inner_state(self) -> None:
        """Points ``param_groups`` and ``state`` at the inner optimizer's (after init and after a load)."""
        self.param_groups = self.inner.param_groups
        self.state = self.inner.state

    @property
    def master_weights(self) -> list[torch.Tensor]:
        """The fp32 masters, one per model parameter in order (a fp32 parameter is its own master).

        Returns:
            A new list of the master tensors.
        """
        return list(self._masters)

    def _copies(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """``(model parameter, master)`` pairs where the master is a separate fp32 copy."""
        return ((p, m) for p, m in zip(self._model_params, self._masters, strict=True) if m is not p)

    def _follow_devices(self) -> None:
        """Moves masters (in place, so the inner optimizer keeps them) to their weights' devices."""
        for p, m in self._copies():
            if m.device != p.device:
                m.data = m.data.to(p.device)

    @torch.no_grad()
    def _grads_to_masters(self) -> None:
        """Copies the bf16 gradients into fp32 master gradients, once per update."""
        if self._grads_on_masters:
            return
        self._follow_devices()
        for p, m in self._copies():
            m.grad = None if p.grad is None else p.grad.to(MASTER_DTYPE)
        self._grads_on_masters = True

    def clip_grad_norm_(self, max_norm: float, params: Iterable[torch.Tensor] | None = None) -> torch.Tensor:
        """Clips the fp32 master gradients (of all parameters, or of ``params`` only).

        Args:
            max_norm: Maximum total L2 norm.
            params: Model parameters whose masters to clip together (default: all of them).

        Returns:
            The total norm before clipping, computed in fp32.

        Raises:
            ValueError: If a parameter in ``params`` is not managed by this optimizer.
        """
        self._grads_to_masters()
        if params is None:
            return torch.nn.utils.clip_grad_norm_(self._masters, max_norm)
        try:
            masters = [self._master_by_param[id(p)] for p in params]
        except KeyError as err:
            raise ValueError("clip_grad_norm_ got a parameter not managed by this MasterWeightOptimizer") from err
        return torch.nn.utils.clip_grad_norm_(masters, max_norm)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:
        """One update: gradients to the masters, inner step on the masters, masters rounded into the weights.

        Args:
            closure: Not supported (the inner step must see the fp32 gradients).

        Raises:
            ValueError: If a closure is passed.
        """
        if closure is not None:
            raise ValueError("MasterWeightOptimizer.step does not support closures")
        self._grads_to_masters()
        self.inner.step()
        for p, m in self._copies():
            p.copy_(m)        # round to nearest bf16
            m.grad = None     # the fp32 gradient copy only lives during the update
        self._grads_on_masters = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clears the gradients of the model parameters and of the masters.

        Args:
            set_to_none: Free the gradients instead of filling them with zeros.
        """
        for tensor in (*self._model_params, *self._masters):
            if tensor.grad is not None and not set_to_none:
                tensor.grad.zero_()
            elif set_to_none:
                tensor.grad = None
        self._grads_on_masters = False

    def state_dict(self) -> dict[str, Any]:
        """The inner optimizer's state plus the fp32 masters, so a resume continues exactly.

        Returns:
            ``{"inner": inner state dict, "master_weights": [fp32 tensor, or None for an fp32 parameter]}``.
        """
        masters = [None if m is p else m.detach() for p, m in zip(self._model_params, self._masters, strict=True)]
        return {"inner": self.inner.state_dict(), "master_weights": masters}

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restores what ``state_dict`` saved and rounds the masters into the model's weights.

        Args:
            state_dict: Output of ``state_dict``.

        Raises:
            ValueError: If it is not a ``MasterWeightOptimizer`` state or has a different parameter count.
        """
        if not isinstance(state_dict, dict) or set(state_dict) != STATE_KEYS:
            raise ValueError("not a MasterWeightOptimizer state (expected keys 'inner' and 'master_weights'); "
                             "was the run saved with another precision than 'bf16_master'?")
        saved = state_dict["master_weights"]
        if len(saved) != len(self._masters):
            raise ValueError(f"saved state has {len(saved)} master weights, this optimizer {len(self._masters)}")
        self._follow_devices()
        for p, m, s in zip(self._model_params, self._masters, saved, strict=True):
            if s is not None and m is not p:
                m.copy_(s)
                p.copy_(m)
        self.inner.load_state_dict(state_dict["inner"])
        self._share_inner_state()

    def extra_bytes(self) -> int:
        """Bytes held by the separate fp32 masters and their gradients (for memory accounting).

        Returns:
            The byte count.
        """
        tensors = [t for _, m in self._copies() for t in (m, m.grad) if t is not None]
        return sum(t.numel() * t.element_size() for t in tensors)
