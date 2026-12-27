"""``MoEConfig``: how many experts, how many per token, which layers, and the auxiliary-loss weights."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

LAYER_PRESETS = ("all", "every_other")


@dataclass(frozen=True)
class MoEConfig:
    """Mixture-of-experts settings of a hybrid dense + MoE Gemma 3.

    Attributes:
        n_experts: Experts per MoE layer.
        top_k: Experts each token is sent to (1 = Switch Transformer, 2 = Mixtral / GShard).
        expert_hidden_dim: Hidden size of each expert's gated MLP; ``None`` = the model's ``hidden_dim``.
            ``hidden_dim // top_k`` keeps the active feed-forward parameters equal to the dense model's.
        layers: Which blocks use MoE: ``"all"``, ``"every_other"`` (blocks 1, 3, 5, ...) or a list of
            block indices.
        aux_loss_coef: Weight of the Switch load-balancing loss added to the training loss.
        z_loss_coef: Weight of the router z-loss (ST-MoE); ``0`` disables it.
    """

    n_experts: int
    top_k: int = 1
    expert_hidden_dim: int | None = None
    layers: str | Sequence[int] = "every_other"
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.0

    def __post_init__(self) -> None:
        """Validates the settings.

        Raises:
            ValueError: If a count is not positive, ``top_k > n_experts``, a coefficient is negative,
                or ``layers`` is an unknown preset.
        """
        if self.n_experts < 1 or self.top_k < 1:
            raise ValueError(f"n_experts and top_k must be >= 1, got {self.n_experts} and {self.top_k}")
        if self.top_k > self.n_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed n_experts ({self.n_experts})")
        if self.expert_hidden_dim is not None and self.expert_hidden_dim < 1:
            raise ValueError(f"expert_hidden_dim must be >= 1, got {self.expert_hidden_dim}")
        if self.aux_loss_coef < 0 or self.z_loss_coef < 0:
            raise ValueError("aux_loss_coef and z_loss_coef must be >= 0")
        if isinstance(self.layers, str) and self.layers not in LAYER_PRESETS:
            raise ValueError(f"layers must be one of {LAYER_PRESETS} or a list of indices, got {self.layers!r}")
        if not isinstance(self.layers, str):
            object.__setattr__(self, "layers", tuple(int(i) for i in self.layers))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> MoEConfig:
        """Builds the config from a JSON-style dict (e.g. the ``"moe"`` entry of a model config).

        Args:
            values: Keys among the attribute names.

        Returns:
            The config.

        Raises:
            ValueError: If a key is unknown or a value is invalid.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown MoE config keys {unknown}; expected some of {sorted(known)}")
        return cls(**values)

    def layer_indices(self, n_layers: int) -> tuple[int, ...]:
        """The block indices that get an MoE feed-forward.

        Args:
            n_layers: Number of blocks of the model.

        Returns:
            Sorted, unique indices.

        Raises:
            ValueError: If an explicit index is outside ``[0, n_layers)``.
        """
        if self.layers == "all":
            return tuple(range(n_layers))
        if self.layers == "every_other":
            return tuple(range(1, n_layers, 2))
        bad = [i for i in self.layers if not 0 <= i < n_layers]
        if bad:
            raise ValueError(f"MoE layer indices {bad} out of range for {n_layers} layers")
        return tuple(sorted(set(self.layers)))

    def expert_config(self, model_cfg: dict) -> dict:
        """The model config one expert is built from (``hidden_dim`` replaced by the expert size).

        Args:
            model_cfg: Model config with ``emb_dim``, ``hidden_dim`` and ``dtype``.

        Returns:
            A new dict.
        """
        hidden = self.expert_hidden_dim or model_cfg["hidden_dim"]
        return {**model_cfg, "hidden_dim": hidden}
