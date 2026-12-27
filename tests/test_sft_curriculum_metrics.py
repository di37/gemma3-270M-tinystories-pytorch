"""SFT curriculum ordering, exact match / token F1, and their wiring into the SFT trainer."""
import argparse
import json

import pytest
import torch

from alignment_fixtures import SAMPLE_TEXT, TINY_CONFIG, tiny_model


def _ex(n):
    return ([1] * n, [1] * n)


# ---------- curriculum ----------

def test_no_curriculum_is_the_shuffled_order():
    from alignment.data.sft import curriculum_batches, iterate_batches
    examples = [_ex(n) for n in (5, 1, 4, 2, 3, 6)]
    for none in (None, "none"):
        assert list(curriculum_batches(examples, 2, seed=3, epochs=2, curriculum=none)) == \
            list(iterate_batches(examples, 2, seed=3, epochs=2))


def test_length_curriculum_serves_shortest_examples_first_every_epoch():
    from alignment.data.sft import curriculum_batches
    examples = [_ex(n) for n in (5, 1, 4, 2, 3, 6, 7)]
    batches = list(curriculum_batches(examples, 2, seed=0, epochs=2, curriculum="length"))
    lengths = [[len(x) for x, _ in b] for b in batches]
    assert lengths == [[1, 2], [3, 4], [5, 6]] * 2       # the incomplete last batch (7) is dropped
    assert [len(x) for x, _ in examples] == [5, 1, 4, 2, 3, 6, 7]   # input order untouched


def test_unknown_curriculum_is_rejected():
    from alignment.data.sft import check_curriculum
    with pytest.raises(ValueError, match="curriculum"):
        check_curriculum("longest")


# ---------- exact match and token F1 ----------

def test_normalize_answer_lowercases_and_drops_punctuation_articles_and_extra_spaces():
    from alignment.evaluation.metrics import normalize_answer
    assert normalize_answer("  The Cat, sat on   a MAT!  ") == "cat sat on mat"
    assert normalize_answer("An apple.") == "apple"


def test_exact_match_and_token_f1():
    from alignment.evaluation.metrics import exact_match, token_f1
    assert exact_match("The cat sat.", "cat  sat") == 1.0
    assert exact_match("the cat", "the dog") == 0.0
    # pred tokens: cat sat on mat (4), gold: cat sat (2), overlap 2 -> P 0.5, R 1, F1 2/3
    assert token_f1("the cat sat on the mat", "a cat sat") == pytest.approx(2 / 3)
    assert token_f1("dog", "cat") == 0.0
    assert token_f1("", "") == 1.0 and token_f1("", "cat") == 0.0
    assert token_f1("cat cat", "cat") == pytest.approx(2 / 3)    # repeated tokens count once each


def test_mean_match_scores():
    from alignment.evaluation.metrics import match_scores
    scores = match_scores(["cat sat", "dog"], ["The cat sat", "a cat"])
    assert scores == {"exact_match": pytest.approx(0.5), "token_f1": pytest.approx(0.5)}
    assert match_scores([], []) == {"exact_match": None, "token_f1": None}


# ---------- SFT trainer wiring ----------

def _trainer(tmp_path, **cfg_overrides):
    from alignment.trainers.sft import SFTTrainer
    from core.runtime import Runtime
    data = tmp_path / "instruct.txt"
    data.write_text(SAMPLE_TEXT * 3)
    model_cfg = tmp_path / "model_config.json"
    model_cfg.write_text(json.dumps(TINY_CONFIG))
    init = tmp_path / "init.pt"
    torch.save(tiny_model().state_dict(), init)
    cfg = json.loads(open("config/sft_config.json").read())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg.update(batch_size=2, logger="local", log_path=str(tmp_path / "log.jsonl"), **cfg_overrides)
    args = argparse.Namespace(init=str(init), model_config=str(model_cfg), train_file=str(data),
                              valid_file=str(data), limit=None, max_steps=2, out=str(tmp_path / "sft.pt"))
    return SFTTrainer(args, cfg, Runtime.resolve("cpu"))


def test_sft_trainer_rejects_bad_new_keys(tmp_path):
    with pytest.raises(ValueError, match="curriculum"):
        _trainer(tmp_path, curriculum="random")
    with pytest.raises(ValueError, match="eval_generate_n"):
        _trainer(tmp_path, eval_generate_n=-1)


def test_sft_trainer_length_curriculum_orders_batches(tmp_path):
    trainer = _trainer(tmp_path, curriculum="length")
    lengths = [len(x) for batch in trainer.batches() for x, _ in batch]
    assert lengths == sorted(lengths)


def test_sft_generation_metrics_are_off_by_default_and_logged_when_enabled(tmp_path, capsys):
    from core.run_logger import RunLogger
    trainer = _trainer(tmp_path)
    assert trainer.generation_metrics() is None
    trainer = _trainer(tmp_path, eval_generate_n=2, eval_max_new_tokens=4)
    scores = trainer.generation_metrics()
    assert set(scores) == {"exact_match", "token_f1"}
    assert 0.0 <= scores["token_f1"] <= 1.0
    with RunLogger(backend="local", project="t", config={}, log_path=str(tmp_path / "log.jsonl")) as run:
        trainer.evaluate_during_training(1, run)
    out = capsys.readouterr().out
    assert "exact match" in out and "token F1" in out
    assert {"exact_match", "token_f1"} <= set(trainer.history[-1])
