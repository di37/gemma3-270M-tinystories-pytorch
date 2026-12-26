"""Gemma3Model's split forward pass (hidden_states / logits) and generate()."""
import torch
import torch.nn.functional as F

from alignment_fixtures import EOS, tiny_model


def _reference_generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """The original notebook generate(), kept verbatim to pin the default behaviour."""
    for _ in range(max_new_tokens):
        ctx_len = model.cfg["context_length"]
        idx_cond = idx if idx.size(1) <= ctx_len else idx[:, -ctx_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def test_forward_is_logits_of_hidden_states_plus_loss():
    model = tiny_model()
    x = torch.randint(0, 50257, (2, 40))
    with torch.no_grad():
        logits, loss = model(x, x)
        expected = model.logits(model.hidden_states(x))
    assert torch.equal(logits, expected)
    assert torch.equal(loss, F.cross_entropy(expected.reshape(-1, expected.size(-1)), x.reshape(-1)))
    assert model(x)[1] is None


def test_state_dict_has_no_rope_buffers():
    """RoPE tables are non-persistent, so checkpoints only hold learned weights."""
    keys = list(tiny_model().state_dict())
    assert not any("cos_" in k or "sin_" in k for k in keys)
    assert keys[0] == "tok_emb.weight" and keys[-1] == "out_head.weight"


def test_generate_default_behaviour_is_unchanged():
    model = tiny_model().eval()
    prompt = torch.tensor([[11, 12, 13]])
    for kwargs in ({}, {"temperature": 0.7, "top_k": 5}):
        torch.manual_seed(4)
        expected = _reference_generate(model, prompt, 6, **kwargs)
        torch.manual_seed(4)
        assert torch.equal(model.generate(prompt, 6, **kwargs), expected)


def test_generate_temperature_zero_is_greedy():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    out = model.generate(prompt, 4, temperature=0)
    ids = prompt
    for _ in range(4):
        ids = torch.cat([ids, model(ids)[0][:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(out, ids)


def test_generate_stops_once_every_row_produced_eos():
    model = tiny_model().eval()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.weight[EOS] = 1.0          # every position now prefers end-of-text
    prompt = torch.tensor([[5, 6], [7, 8]])
    out = model.generate(prompt, 10, temperature=0, eos_id=EOS)
    assert out.shape == (2, 3) and out[:, -1].tolist() == [EOS, EOS]
    assert model.generate(prompt, 10, temperature=0).shape == (2, 12)   # without eos_id: full length
