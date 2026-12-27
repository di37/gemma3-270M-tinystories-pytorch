"""The shared helpers in tutorial/code/tutorial_lib.py: size_parser defaults, meta_model, count_parameters."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "tutorial" / "code"))
import tutorial_lib  # noqa: E402

from architecture import Gemma3Model, load_model_config  # noqa: E402

TINY = "config/sizes/tiny/model_config.json"


def test_size_parser_uses_the_environment_default(monkeypatch):
    monkeypatch.setenv("SIZE", "tiny")
    assert tutorial_lib.size_parser("x").parse_args([]).size == "tiny"


def test_size_parser_fixed_default_ignores_the_environment(monkeypatch):
    monkeypatch.setenv("SIZE", "tiny")
    parser = tutorial_lib.size_parser("x", device=False, default="full")
    assert parser.parse_args([]).size == "full"
    assert parser.parse_args(["--size", "small"]).size == "small"
    assert "(default: full)" in parser.format_help()


def test_size_parser_fixed_default_must_be_a_preset():
    with pytest.raises(SystemExit):
        tutorial_lib.size_parser("x", default="no-such-preset")


def test_size_parser_without_device_has_no_device_flag():
    parser = tutorial_lib.size_parser("x", device=False)
    assert "--device" not in parser.format_help()


def test_meta_model_has_shapes_but_no_memory():
    model = tutorial_lib.meta_model(load_model_config(TINY))
    assert isinstance(model, Gemma3Model)
    assert all(p.is_meta and p.dtype == torch.float32 for p in model.parameters())


def test_meta_model_applies_changes():
    model = tutorial_lib.meta_model(load_model_config(TINY), n_kv_groups=2, vocab_size=1000)
    assert model.cfg["n_kv_groups"] == 2
    assert model.tok_emb.weight.shape[0] == 1000


def test_count_parameters_matches_a_real_model():
    model_config = load_model_config(TINY, dtype=torch.float32)
    real = sum(p.numel() for p in Gemma3Model(model_config).parameters())
    assert tutorial_lib.count_parameters(model_config) == real
    assert tutorial_lib.count_parameters(model_config, vocab_size=1000) < real
