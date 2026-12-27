"""``MoETransformerBlock``: the Gemma 3 block with its MLP replaced by a mixture of experts.

It subclasses ``block.transformer.TransformerBlock`` and swaps only ``self.ff``, so attention, the four
RMSNorms, the residual connections and the ``forward`` signature are inherited unchanged: anything
that can call a dense block can call this one.
"""

from __future__ import annotations

from block.transformer import TransformerBlock
from moe.config import MoEConfig
from moe.layer import MoEFeedForward


class MoETransformerBlock(TransformerBlock):
    """A ``TransformerBlock`` whose ``ff`` is a ``MoEFeedForward``.

    Attributes:
        ff: The ``MoEFeedForward`` (router + experts); its ``last_stats`` hold the router losses.
    """

    def __init__(self, cfg: dict, attn_type: str, moe: MoEConfig) -> None:
        """Builds the dense block, then replaces its feed-forward.

        Args:
            cfg: Model config (see ``TransformerBlock``).
            attn_type: ``"sliding_attention"`` or ``"full_attention"``.
            moe: MoE settings.
        """
        super().__init__(cfg, attn_type)
        self.ff = MoEFeedForward(cfg, moe)
