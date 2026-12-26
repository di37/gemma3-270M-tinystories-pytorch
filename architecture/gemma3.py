"""The Gemma 3 language model: embeddings, a stack of transformer blocks, final norm, output head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from block.rms_norm import RMSNorm
from block.rope import compute_rope_params
from block.transformer import TransformerBlock
from core.sampling import sample_next


class Gemma3Model(nn.Module):
    """Gemma 3 decoder (270M shape by default) with untied input and output embeddings.

    The forward pass is split in two public steps so other stages can reuse the trunk:

    * ``hidden_states(input_ids)``: embeddings -> blocks -> final RMSNorm, shape ``(B, T, emb_dim)``.
    * ``logits(hidden)``: the output head, shape ``(B, T, vocab_size)``.

    ``forward`` is ``logits(hidden_states(x))`` plus an optional cross-entropy loss; the reward model
    and the PPO value head read ``hidden_states`` directly.

    Attributes:
        tok_emb: Token embedding ``(vocab_size, emb_dim)``.
        blocks: The transformer blocks, one per entry of ``cfg["layer_types"]``.
        final_norm: RMSNorm applied after the last block.
        out_head: Linear ``emb_dim -> vocab_size`` (not tied to ``tok_emb``).
        cfg: The model config dict; ``cfg["dtype"]`` is the weight dtype.
        cos_local, sin_local: RoPE tables for sliding-window layers (non-persistent buffers).
        cos_global, sin_global: RoPE tables for full-attention layers (non-persistent buffers).
    """

    def __init__(self, cfg: dict) -> None:
        """Builds the model.

        Args:
            cfg: Model config (see ``config/model_config.json``) whose ``"dtype"`` is a
                ``torch.dtype``, e.g. ``load_model_config(dtype=torch.float32)``.

        Raises:
            AssertionError: If ``layer_types`` does not list exactly ``n_layers`` entries.
        """
        super().__init__()
        assert cfg["layer_types"] is not None and len(cfg["layer_types"]) == cfg["n_layers"]

        # Main model parameters
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])

        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, attn_type) for attn_type in cfg["layer_types"]
        ])

        self.final_norm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        self.cfg = cfg

        # Reusable utilities: one RoPE table per base (local layers 10k, global layers 1M)
        for name, base in (("local", cfg["rope_local_base"]), ("global", cfg["rope_base"])):
            cos, sin = compute_rope_params(
                head_dim=cfg["head_dim"],
                theta_base=base,
                context_length=cfg["context_length"],
                dtype=torch.float32,
            )
            self.register_buffer(f"cos_{name}", cos, persistent=False)
            self.register_buffer(f"sin_{name}", sin, persistent=False)

    def _create_masks(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(mask_global, mask_local)``: boolean ``(T, T)`` causal masks, ``True`` = may not attend.

        Args:
            seq_len: Sequence length ``T``.
            device: Device of the masks.
        """
        ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)

        # mask_global (future is masked: j > i)
        #     j:  0 1 2 3 4 5 6 7
        #  i
        #     0:  0 1 1 1 1 1 1 1
        #     1:  0 0 1 1 1 1 1 1
        #     2:  0 0 0 1 1 1 1 1
        #     3:  0 0 0 0 1 1 1 1
        #     4:  0 0 0 0 0 1 1 1
        #     5:  0 0 0 0 0 0 1 1
        #     6:  0 0 0 0 0 0 0 1
        #     7:  0 0 0 0 0 0 0 0
        mask_global = torch.triu(ones, diagonal=1)

        # far_past (too far back is masked: i - j >= sliding_window)
        # where sliding_window = 4
        #     j:  0 1 2 3 4 5 6 7
        #  i
        #     0:  0 0 0 0 0 0 0 0
        #     1:  0 0 0 0 0 0 0 0
        #     2:  0 0 0 0 0 0 0 0
        #     3:  0 0 0 0 0 0 0 0
        #     4:  1 0 0 0 0 0 0 0
        #     5:  1 1 0 0 0 0 0 0
        #     6:  1 1 1 0 0 0 0 0
        #     7:  1 1 1 1 0 0 0 0
        far_past = torch.triu(ones, diagonal=self.cfg["sliding_window"]).T

        # Local (sliding_window) = future OR far-past
        # mask_local
        #     j:  0 1 2 3 4 5 6 7
        # i
        # 0:      0 1 1 1 1 1 1 1
        # 1:      0 0 1 1 1 1 1 1
        # 2:      0 0 0 1 1 1 1 1
        # 3:      0 0 0 0 1 1 1 1
        # 4:      1 0 0 0 0 1 1 1
        # 5:      1 1 0 0 0 0 1 1
        # 6:      1 1 1 0 0 0 0 1
        # 7:      1 1 1 1 0 0 0 0
        mask_local = mask_global | far_past
        return mask_global, mask_local

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Runs the trunk: embeddings, every block, then the final RMSNorm.

        Args:
            input_ids: Token ids of shape ``(B, T)``.

        Returns:
            Hidden states of shape ``(B, T, emb_dim)``, the input of the output head.
        """
        _, seq_len = input_ids.shape
        x = self.tok_emb(input_ids) * (self.cfg["emb_dim"] ** 0.5)
        mask_global, mask_local = self._create_masks(seq_len, x.device)

        for block in self.blocks:
            x = block(
                x,
                mask_global=mask_global,
                mask_local=mask_local,
                cos_global=self.cos_global,
                sin_global=self.sin_global,
                cos_local=self.cos_local,
                sin_local=self.sin_local,
            )

        return self.final_norm(x)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Applies the output head to ``hidden_states`` output.

        Args:
            hidden: Hidden states of shape ``(B, T, emb_dim)``.

        Returns:
            Vocabulary logits of shape ``(B, T, vocab_size)``.
        """
        return self.out_head(hidden.to(self.cfg["dtype"]))

    def forward(self, input_ids: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Computes the logits and, with targets, the mean next-token cross-entropy.

        Args:
            input_ids: Token ids of shape ``(B, T)``.
            targets: Optional target ids of shape ``(B, T)`` (already shifted by one position).

        Returns:
            ``(logits, loss)``: logits of shape ``(B, T, vocab_size)``; the scalar loss, or ``None``
            without targets.
        """
        logits = self.logits(self.hidden_states(input_ids))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
        """Extends each sequence by sampling one token at a time.

        There is no KV cache: every step re-runs the (last ``context_length`` tokens of the)
        sequence. Sampling happens in the logits' own dtype, as in the original notebook code.

        Args:
            idx: Prompt token ids of shape ``(B, T)``.
            max_new_tokens: Upper bound on the number of tokens appended.
            temperature: Softmax temperature; ``0`` picks the most likely token (greedy).
            top_k: If set, sample only among the ``top_k`` most likely tokens.
            eos_id: If set, stop early once every row has produced this id (rows that finish
                first keep sampling until then; the batched alignment sampler pads instead).

        Returns:
            Token ids of shape ``(B, T + n)`` with ``n <= max_new_tokens``.
        """
        ctx_len = self.cfg["context_length"]
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
            logits, _ = self(idx_cond)  # targets=None by default
            idx_next = sample_next(logits[:, -1, :], temperature, top_k).unsqueeze(1)
            idx = torch.cat((idx, idx_next), dim=1)
            if eos_id is not None:
                finished = finished | (idx_next.squeeze(1) == eos_id)
                if bool(finished.all()):
                    break
        return idx
