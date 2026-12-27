"""Loading any checkpoint the pipeline writes, and sample.py on top of it."""
import pytest
import torch
from alignment_fixtures import EOS, TINY_CONFIG
from analysis_fixtures import load_script, write_checkpoints, write_model_config


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("name, kind", [("pretrained", "state_dict"), ("sft", "lm"), ("ppo", "lm"),
                                        ("grpo", "lm"), ("reward", "reward")])
def test_load_checkpoint_reads_every_format(tmp_path, name, kind):
    from analysis.checkpoints import checkpoint_kind, load_checkpoint
    model, paths = write_checkpoints(tmp_path)
    loaded = load_checkpoint(paths[name], write_model_config(tmp_path))
    assert checkpoint_kind(paths[name]) == kind and loaded.kind == kind
    assert _same_weights(loaded.model, model)
    assert loaded.model_config["emb_dim"] == TINY_CONFIG["emb_dim"]
    assert not loaded.model.training
    assert str(paths[name]) in loaded.describe()


def test_load_checkpoint_errors_are_clear(tmp_path):
    from analysis.checkpoints import load_checkpoint
    with pytest.raises(SystemExit, match="not found"):
        load_checkpoint(tmp_path / "missing.pt")
    torch.save({"something": {"else": torch.zeros(1)}}, tmp_path / "odd.pt")
    with pytest.raises(SystemExit, match="not a checkpoint"):
        load_checkpoint(tmp_path / "odd.pt")


def test_instruction_prompt_uses_the_sft_template():
    from alignment.data.instruct import format_prompt
    from analysis.generation import instruction_prompt
    text = instruction_prompt("A dog finds a ball.", words="dog, ball", features="Dialogue")
    assert text == format_prompt({"words": ["dog", "ball"], "features": ["Dialogue"],
                                  "summary": "A dog finds a ball."})
    assert instruction_prompt(None, words="dog", features=None) == "Write a story.\nWords: dog\nStory:"


def test_encode_prompt_starts_empty_prompts_at_end_of_text():
    from alignment.data.instruct import get_tokenizer
    from analysis.generation import encode_text
    enc = get_tokenizer()
    assert encode_text(enc, "") == [EOS]
    assert encode_text(enc, "Once upon a time") == enc.encode_ordinary("Once upon a time")


def test_sample_completions_are_seeded_and_stop_at_end_of_text():
    from alignment_fixtures import tiny_model
    from analysis.generation import Completion, sample_completions
    model = tiny_model().eval()
    kwargs = {"num_samples": 3, "max_new_tokens": 6, "temperature": 1.0, "top_k": 50}
    torch.manual_seed(1)
    first = sample_completions(model, [464, 3290], **kwargs)
    torch.manual_seed(1)
    assert sample_completions(model, [464, 3290], **kwargs) == first
    assert len(first) == 3 and all(isinstance(c, Completion) and len(c.ids) <= 6 for c in first)
    stopped = Completion.from_ids([10, 11, EOS])
    assert stopped.ids == (10, 11) and stopped.ended


@pytest.mark.parametrize("name", ["pretrained", "sft", "ppo", "grpo"])
def test_sample_script_runs_on_every_policy_checkpoint(tmp_path, capsys, name):
    _, paths = write_checkpoints(tmp_path)
    sample = load_script("sample.py")
    argv = ["--checkpoint", str(paths[name]), "--model_config", str(write_model_config(tmp_path)),
            "--device", "cpu", "--max_new_tokens", "5", "--num_samples", "2", "--seed", "3"]
    sample.main(argv + ["--prompt", "Once upon a time"])
    out = capsys.readouterr().out
    assert out.count("--- sample") == 2 and "Once upon a time" in out
    sample.main(argv + ["--prompt", "Once upon a time"])
    assert capsys.readouterr().out == out            # same seed, same text


def test_sample_script_instruction_mode_and_greedy(tmp_path, capsys):
    _, paths = write_checkpoints(tmp_path)
    sample = load_script("sample.py")
    sample.main(["--checkpoint", str(paths["sft"]), "--device", "cpu", "--instruction", "A cat naps.",
                 "--words", "cat", "--max_new_tokens", "4", "--temperature", "0"])
    out = capsys.readouterr().out
    assert "Write a story.\nWords: cat\nSummary: A cat naps.\nStory:" in out


def test_sample_script_rejects_bad_arguments(tmp_path):
    _, paths = write_checkpoints(tmp_path)
    sample = load_script("sample.py")
    base = ["--checkpoint", str(paths["sft"]), "--device", "cpu"]
    with pytest.raises(SystemExit):
        sample.main(base + ["--prompt", "x", "--instruction", "y"])
    with pytest.raises(SystemExit, match="max_new_tokens"):
        sample.main(base + ["--max_new_tokens", "0"])
    with pytest.raises(SystemExit, match="context_length"):
        sample.main(base + ["--max_new_tokens", str(TINY_CONFIG["context_length"] + 1)])


def test_sample_script_top_p(tmp_path, capsys, monkeypatch):
    _, paths = write_checkpoints(tmp_path)
    sample = load_script("sample.py")
    seen = {}
    real = sample.sample_completions

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(sample, "sample_completions", spy)
    base = ["--checkpoint", str(paths["sft"]), "--device", "cpu", "--prompt", "Once", "--max_new_tokens", "3"]
    sample.main(base + ["--top_p", "0.9"])
    assert seen["top_p"] == 0.9 and "--- sample 1/1" in capsys.readouterr().out
    sample.main(base)
    assert seen["top_p"] is None                     # default: no top-p filter, as before
    for bad in ("0", "1.5", "-0.1"):
        with pytest.raises(SystemExit, match="top_p"):
            sample.main(base + ["--top_p", bad])
