import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Rollouts shared by PPO and GRPO: pick prompts, sample responses, pack them into one tensor, and
# compute per-token log-probabilities.
#
# Layout of a packed batch (right-padded; P = prompt token, R = response token, . = padding):
#
#   input_ids       [P P P R R R .]
#   attention_mask  [1 1 1 1 1 1 0]
#   action_mask       [0 0 1 1 1 0]      one shorter: position t holds the log-prob of token t+1,
#                                        so 1 marks the positions that *produced* response tokens.

import time

import torch
import torch.nn.functional as F

from alignment.instruct import PAD_ID
from alignment.sampling import generate


def select_prompts(prompts, step, batch_size):
    """The step-th batch of prompts, cycling through the whole pool and wrapping around its end."""
    start = (step * batch_size) % len(prompts)
    return [prompts[(start + i) % len(prompts)] for i in range(batch_size)]


def pack(prompts, responses, pad_id=PAD_ID):
    """Lists of prompt ids and response ids -> input_ids, attention_mask (B, T), action_mask (B, T-1)."""
    rows = [p + r for p, r in zip(prompts, responses)]
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
    action_mask = torch.zeros(len(rows), width - 1)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        input_ids[i, :len(p) + len(r)] = torch.tensor(p + r)
        attention_mask[i, :len(p) + len(r)] = 1
        action_mask[i, len(p) - 1:len(p) + len(r) - 1] = 1.0
    return {"input_ids": input_ids, "attention_mask": attention_mask, "action_mask": action_mask}


def token_logprobs(logits, input_ids):
    """log pi(token t+1 | tokens <= t) for every position, always in float32.

    Under bf16 autocast the logits are bf16; a log-softmax over 50,257 entries in bf16 loses about
    two decimal digits, enough to make PPO's probability ratios noisy. So upcast first.
    """
    logprobs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return logprobs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def sequence_logprobs(model, input_ids, ctx):
    with ctx:
        logits, _ = model(input_ids)
    return token_logprobs(logits, input_ids)


@torch.no_grad()
def reward_scores(reward_model, batch, ctx):
    with ctx:
        return reward_model(batch["input_ids"], batch["attention_mask"]).float()


def sample_batch(model, prompts, sampling, device, ctx):
    """Sample one response per prompt and pack. `sampling` holds max_new_tokens, temperature, top_k.

    Returns (batch on device, responses, generation stats)."""
    model.eval()
    start = time.perf_counter()
    responses = generate(model, prompts, sampling["max_new_tokens"], sampling["temperature"],
                         sampling.get("top_k"), ctx=ctx)
    seconds = time.perf_counter() - start
    batch = {k: v.to(device) for k, v in pack(prompts, responses).items()}
    n_tokens = sum(len(r) for r in responses)
    stats = {"gen_seconds": seconds, "gen_tokens_per_s": n_tokens / max(seconds, 1e-9),
             "response_len": n_tokens / len(responses)}
    return batch, responses, stats
