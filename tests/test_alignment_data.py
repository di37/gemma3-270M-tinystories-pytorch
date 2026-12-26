"""Instruct parsing, prompt/response formatting, SFT label masking and preference-pair builders."""
import random

import pytest
import torch
import torch.nn.functional as F

from alignment_fixtures import EOS, SAMPLE_TEXT


# ---------- parsing TinyStories-Instruct ----------

def test_parse_records_skips_headless_fragment_and_reads_every_field():
    from alignment.data.instruct import parse_records
    records = parse_records(SAMPLE_TEXT)
    assert len(records) == 3                      # the leading fragment has no Story: and is skipped

    first = records[0]
    assert first["features"] == ["Dialogue"]
    assert first["words"] == []
    assert first["summary"] == "Tom and Anna fly on a big plane."
    assert first["story"].startswith("Tom and Anna are brother and sister.")
    assert first["story"].endswith("They are flying to their holiday.")
    assert "\n" in first["story"]                 # paragraph breaks survive


def test_parse_records_handles_summary_after_story_and_inline_story():
    from alignment.data.instruct import parse_records
    _, second, third = parse_records(SAMPLE_TEXT)
    assert second["words"] == ["escape", "war", "tall"]
    assert second["features"] == ["Dialogue", "BadEnding"]
    assert second["summary"] == "Tom and Lily escape from a scary house."   # the first Summary wins
    assert second["story"].endswith("They ran until they reached a tall tree.")
    assert "Summary" not in second["story"]
    assert third["story"] == "Once upon a time, a girl met a waffle. It was new."
    assert third["summary"] is None and third["features"] == []


def test_load_records_streams_with_skip_limit_and_word_filter(tmp_path):
    from alignment.data.instruct import load_records
    path = tmp_path / "sample.txt"
    path.write_text(SAMPLE_TEXT)
    assert [r["words"] for r in load_records(path)] == [[], ["escape", "war", "tall"], ["meet", "waffle", "new"]]
    assert len(load_records(path, limit=2)) == 2
    assert load_records(path, skip=1, limit=1)[0]["words"] == ["escape", "war", "tall"]
    assert all(r["words"] for r in load_records(path, require_words=True))


# ---------- prompt / response formatting ----------

def test_prompt_lists_only_present_fields_in_fixed_order():
    from alignment.data.instruct import format_prompt
    record = {"words": ["dog", "ball"], "features": ["Dialogue"], "summary": "A dog plays.", "story": "x"}
    assert format_prompt(record) == (
        "Write a story.\nWords: dog, ball\nFeatures: Dialogue\nSummary: A dog plays.\nStory:"
    )
    assert format_prompt({"words": [], "features": [], "summary": None, "story": "x"}) == "Write a story.\nStory:"


def test_response_is_space_story_end_of_text():
    from alignment.data.instruct import encode_response, format_response, get_tokenizer
    assert format_response("The end.") == " The end.<|endoftext|>"
    enc = get_tokenizer()
    ids = encode_response(enc, "The end.")
    assert ids[-1] == EOS and EOS not in ids[:-1]
    assert enc.decode(ids[:-1]) == " The end."


# ---------- SFT label masking ----------

def test_sft_labels_mask_prompt_and_keep_response_with_eos():
    from alignment.data.sft import build_sft_example
    ids, labels = build_sft_example([11, 12, 13], [21, 22, EOS], max_len=10)
    assert ids == [11, 12, 13, 21, 22, EOS]
    assert labels == [-100, -100, -100, 21, 22, EOS]
    assert build_sft_example([11, 12, 13], [21, 22, EOS], max_len=5) is None   # too long: dropped


def test_sft_collate_pads_inputs_with_eos_and_labels_with_ignore_index():
    from alignment.data.sft import build_sft_example, collate_sft
    a = build_sft_example([1, 2], [3, EOS], max_len=10)
    b = build_sft_example([1], [3, 4, 5, EOS], max_len=10)
    ids, labels = collate_sft([a, b])
    assert ids.tolist() == [[1, 2, 3, EOS, EOS], [1, 3, 4, 5, EOS]]
    assert labels.tolist() == [[-100, -100, 3, EOS, -100], [-100, 3, 4, 5, EOS]]


def test_sft_loss_is_cross_entropy_on_response_tokens_only():
    from alignment.data.sft import sft_loss
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 50257)
    labels = torch.tensor([[-100, -100, 7, 8, -100]])
    # position t predicts label t+1: only positions 1 and 2 count
    expected = F.cross_entropy(logits[0, 1:3], torch.tensor([7, 8]))
    assert sft_loss(logits, labels).item() == pytest.approx(expected.item(), rel=1e-5)


# ---------- preference pairs ----------

STORY = 'Tom had a red ball. "Look!" he said.\nThe ball rolled away. Tom found it under a tree. He was happy.'


def test_split_sentences_handles_quotes_and_newlines():
    from alignment.data.preferences import split_sentences
    assert split_sentences(STORY) == [
        "Tom had a red ball.", '"Look!" he said.', "The ball rolled away.",
        "Tom found it under a tree.", "He was happy.",
    ]


def test_truncated_story_is_a_shorter_prefix_ending_at_a_sentence_boundary():
    from alignment.data.preferences import split_sentences, truncate_story
    for seed in range(20):
        cut = truncate_story(STORY, random.Random(seed))
        assert len(cut) < len(STORY) and STORY.startswith(cut)
        assert cut.endswith((".", "!", "?", '."', '!"', '?"'))
        assert split_sentences(cut) == split_sentences(STORY)[: len(split_sentences(cut))]
    assert truncate_story("Only one sentence.", random.Random(0)) is None


def test_shuffled_story_is_a_different_permutation_of_the_sentences():
    from alignment.data.preferences import shuffle_story, split_sentences
    for seed in range(20):
        mixed = shuffle_story(STORY, random.Random(seed))
        assert mixed != STORY
        assert sorted(split_sentences(mixed)) == sorted(split_sentences(STORY))
        assert mixed.count("\n") == STORY.count("\n")   # layout kept: no formatting cue for the reward model
    assert shuffle_story("Only one sentence.", random.Random(0)) is None


def test_other_story_comes_from_a_different_record():
    from alignment.data.preferences import other_story
    records = [{"story": f"Story number {i}."} for i in range(5)]
    for seed in range(20):
        assert other_story(records, 2, random.Random(seed)) != records[2]["story"]


def test_build_pairs_follow_the_mix_and_fall_back_for_one_sentence_stories():
    from alignment.data.preferences import build_pairs
    records = [{"words": [], "features": [], "summary": None, "story": STORY} for _ in range(30)]
    records += [{"words": [], "features": [], "summary": None, "story": "Just one sentence."}]
    only_shuffle = build_pairs(records, random.Random(0), {"shuffled": 1.0})
    assert {p["kind"] for p in only_shuffle[:-1]} == {"shuffled"}
    assert only_shuffle[-1]["kind"] == "other_story"          # cannot shuffle one sentence
    assert all(p["chosen"] == p["record"]["story"] and p["rejected"] != p["chosen"] for p in only_shuffle)
    mixed = build_pairs(records, random.Random(0), {"other_story": 1, "truncated": 1, "shuffled": 1})
    assert {p["kind"] for p in mixed} == {"other_story", "truncated", "shuffled"}
