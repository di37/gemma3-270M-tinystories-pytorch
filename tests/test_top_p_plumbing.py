"""Top-p reaches every sampler: configs, the batched RL/eval sampler and Gemma3Model.generate.

A vanishingly small nucleus keeps only the most likely token, so it must reproduce greedy decoding.
"""
import torch

from alignment.rl.rollout import sampling_settings
from alignment.rl.sampling import generate as batched_generate
from alignment_fixtures import tiny_model

TINY_P = 1e-9


def test_sampling_settings_carry_top_p():
    base = {"max_new_tokens": 8, "temperature": 1.0, "top_k": 50}
    assert sampling_settings(base)["top_p"] is None
    assert sampling_settings({**base, "top_p": 0.9})["top_p"] == 0.9


def test_model_generate_tiny_top_p_equals_greedy():
    model = tiny_model().eval()
    prompt = torch.tensor([[5, 17, 42, 7]])
    with torch.no_grad():
        greedy = model.generate(prompt, 12, temperature=0.0)
        torch.manual_seed(0)
        nucleus = model.generate(prompt, 12, temperature=1.0, top_p=TINY_P)
    assert torch.equal(greedy, nucleus)


def test_model_generate_without_top_p_is_unchanged():
    model = tiny_model().eval()
    prompt = torch.tensor([[5, 17, 42, 7]])
    with torch.no_grad():
        torch.manual_seed(3)
        a = model.generate(prompt, 10, temperature=1.0, top_k=20)
        torch.manual_seed(3)
        b = model.generate(prompt, 10, temperature=1.0, top_k=20, top_p=None)
    assert torch.equal(a, b)


def test_batched_sampler_tiny_top_p_equals_greedy():
    model = tiny_model().eval()
    prompts = [[5, 17, 42], [9, 3, 11, 30, 2]]
    with torch.no_grad():
        greedy = batched_generate(model, prompts, 10, temperature=0.0)
        torch.manual_seed(1)
        nucleus = batched_generate(model, prompts, 10, temperature=1.0, top_p=TINY_P)
    assert greedy == nucleus


def test_sample_batch_passes_top_p(monkeypatch):
    import alignment.rl.rollout as rollout
    seen = {}

    def fake_generate(model, prompts, max_new_tokens, temperature, top_k, **kwargs):
        seen.update(kwargs)
        return [[1] for _ in prompts]

    monkeypatch.setattr(rollout, "generate", fake_generate)
    settings = sampling_settings({"max_new_tokens": 4, "temperature": 1.0, "top_k": 5, "top_p": 0.8})
    rollout.sample_batch(tiny_model(), [[5, 6]], settings, torch.device("cpu"), None)
    assert seen["top_p"] == 0.8
