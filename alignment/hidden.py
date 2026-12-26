import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# The reward model and the PPO value head read the transformer's last hidden state (the vector just
# before out_head turns it into vocabulary logits). Gemma3Model.forward only returns logits, and the
# baseline stays untouched, so this repeats its forward pass up to final_norm with the model's own
# modules, RoPE buffers and masks. tests/test_alignment_model.py checks that
# model.out_head(final_hidden(model, x)) reproduces model(x) exactly.


def final_hidden(model, input_ids):
    """(B, T) token ids -> (B, T, emb_dim) hidden states after the final RMSNorm."""
    _, seq_len = input_ids.shape
    x = model.tok_emb(input_ids) * (model.cfg["emb_dim"] ** 0.5)
    mask_global, mask_local = model._create_masks(seq_len, x.device)
    for block in model.blocks:
        x = block(
            x,
            mask_global=mask_global,
            mask_local=mask_local,
            cos_global=model.cos_global,
            sin_global=model.sin_global,
            cos_local=model.cos_local,
            sin_local=model.sin_local,
        )
    return model.final_norm(x)


def lm_logits(model, hidden):
    """Logits from final_hidden's output, exactly as Gemma3Model.forward computes them."""
    return model.out_head(hidden.to(model.cfg["dtype"]))
