import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Sampling with temperature and top-k that stops at end-of-text.
#
# The baseline Gemma3Model has no KV cache and no padding mask, so every new token re-runs the whole
# sequence. Prompts of different lengths are still batched: the batch is *right*-padded, and each row
# reads the logits at its own last real position. Causal attention means a row's real tokens never
# look at the padding to their right, so every row sees exactly what it would see alone.
#
#   row 0: [p p p t t . . .]   <- reads logits at index 4, writes the new token at index 5
#   row 1: [p p p p p p t .]   <- reads logits at index 6, writes the new token at index 7

from contextlib import nullcontext

import torch

from alignment.instruct import EOS_ID, PAD_ID


def sample_next(logits, temperature=1.0, top_k=None):
    """(B, V) logits -> (B,) sampled token ids. temperature=0 means greedy."""
    logits = logits.float()
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _check_length(model, prompts, max_new_tokens):
    longest = max(len(p) for p in prompts) + max_new_tokens
    if longest > model.cfg["context_length"]:
        raise ValueError(f"prompt + max_new_tokens = {longest} exceeds context_length {model.cfg['context_length']}")


@torch.no_grad()
def generate(model, prompts, max_new_tokens, temperature=1.0, top_k=None, eos_id=EOS_ID, ctx=None):
    """Sample a response for every prompt (lists of token ids). Returns lists of new token ids; a row
    that produced eos_id ends with it, a row that hit max_new_tokens does not."""
    _check_length(model, prompts, max_new_tokens)
    device = next(model.parameters(), torch.empty(0)).device
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    width = int(lengths.max()) + max_new_tokens
    seq = torch.full((len(prompts), width), PAD_ID, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        seq[i, :len(p)] = torch.tensor(p, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    rows = torch.arange(len(prompts), device=device)
    responses = [[] for _ in prompts]
    for _ in range(max_new_tokens):
        cur = int(lengths.max())                       # nothing to the right of this is real yet
        with ctx or nullcontext():
            logits, _ = model(seq[:, :cur])
        next_ids = sample_next(logits[rows, lengths - 1], temperature, top_k)
        sampled = next_ids.tolist()                    # one device-to-host copy per step
        for i in torch.nonzero(~done).flatten().tolist():
            responses[i].append(sampled[i])
        seq[rows[~done], lengths[~done]] = next_ids[~done]
        lengths = lengths + (~done).long()
        done = done | (next_ids == eos_id)
        if bool(done.all()):
            break
    return responses
