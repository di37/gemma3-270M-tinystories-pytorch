"""data_processor/: byte tokenizer, byte-level BPE training, and the tokenizer comparison."""
import pytest

TEXT = ("Once upon a time, there was a little girl named Lily. She liked to play with her ball. "
        "One day, Lily saw a big dog. The dog was happy. Lily and the dog played all day.\n")
SAMPLE = [TEXT.replace("Lily", name) for name in ("Lily", "Tom", "Mia", "Ben", "Sue")] * 20


# ---------- byte tokenizer ----------

def test_byte_tokenizer_round_trips_any_unicode_text():
    from data_processor.byte_tokenizer import ByteTokenizer
    tok = ByteTokenizer()
    text = "Hi, Lily! Caf\u00e9 \u2603 \U0001F600"
    ids = tok.encode(text)
    assert ids == list(text.encode("utf-8"))
    assert all(0 <= i < 256 for i in ids)
    assert tok.decode(ids) == text


def test_byte_tokenizer_appends_specials_after_the_256_bytes():
    from data_processor.byte_tokenizer import ByteTokenizer
    tok = ByteTokenizer(special_tokens=("<|endoftext|>", "<|pad|>"))
    assert tok.vocab_size == 258
    assert tok.special_id("<|endoftext|>") == 256 and tok.eot_token == 256
    ids = tok.encode("ab", add_eot=True)
    assert ids == [97, 98, 256]
    assert tok.decode(ids) == "ab<|endoftext|>"
    assert tok.decode(ids, skip_special=True) == "ab"


def test_byte_tokenizer_validates_ids_and_specials():
    from data_processor.byte_tokenizer import ByteTokenizer
    tok = ByteTokenizer()
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([300])
    with pytest.raises(ValueError, match="duplicate"):
        ByteTokenizer(special_tokens=("<a>", "<a>"))
    with pytest.raises(KeyError):
        tok.special_id("<missing>")


# ---------- BPE ----------

def test_bpe_trainer_learns_merges_and_round_trips(tmp_path):
    from data_processor.bpe import BPETrainer
    tok = BPETrainer(vocab_size=320, min_frequency=2).train(SAMPLE)
    assert 256 < tok.vocab_size <= 320
    ids = tok.encode(TEXT)
    assert len(ids) < len(TEXT.encode("utf-8"))          # merges compress the text
    assert tok.decode(ids) == TEXT
    assert tok.decode(tok.encode("Zebra \u00e9!")) == "Zebra \u00e9!"   # unseen bytes still encode
    assert tok.eot_token == tok.token_to_id("<|endoftext|>")


def test_bpe_tokenizer_saves_and_loads_identically(tmp_path):
    from data_processor.bpe import BPETokenizer, BPETrainer
    tok = BPETrainer(vocab_size=300).train(SAMPLE)
    path = tok.save(tmp_path / "bpe" / "tokenizer.json")
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(TEXT) == tok.encode(TEXT)
    with pytest.raises(FileNotFoundError):
        BPETokenizer.load(tmp_path / "missing.json")


def test_bpe_trainer_validates_its_settings():
    from data_processor.bpe import BPETrainer
    with pytest.raises(ValueError, match="vocab_size"):
        BPETrainer(vocab_size=100)
    with pytest.raises(ValueError, match="empty"):
        BPETrainer(vocab_size=300).train([])


# ---------- comparison ----------

def test_tokenizer_stats_counts_characters_per_token():
    from data_processor.byte_tokenizer import ByteTokenizer
    from data_processor.tokenizer_compare import tokenizer_stats
    stats = tokenizer_stats("bytes", ByteTokenizer(), ["abcd", "ef"])
    assert (stats.n_chars, stats.n_tokens, stats.vocab_size) == (6, 6, 257)
    assert stats.chars_per_token == pytest.approx(1.0)


def test_compare_ranks_gpt2_above_bytes_on_tinystories_text():
    from data_processor.bpe import BPETrainer
    from data_processor.byte_tokenizer import ByteTokenizer
    from data_processor.tokenizer_compare import compare_tokenizers, format_comparison, gpt2_tokenizer
    tokenizers = {"bytes": ByteTokenizer(), "bpe-300": BPETrainer(vocab_size=300).train(SAMPLE),
                  "gpt2": gpt2_tokenizer()}
    rows = compare_tokenizers(SAMPLE[:5], tokenizers)
    by_name = {r.name: r for r in rows}
    assert by_name["gpt2"].vocab_size == 50257
    assert by_name["gpt2"].chars_per_token > by_name["bpe-300"].chars_per_token > by_name["bytes"].chars_per_token
    table = format_comparison(rows)
    assert "chars/token" in table and "gpt2" in table


def test_comparison_cli_trains_on_one_slice_and_measures_the_next(tmp_path, capsys):
    from data_processor.tokenizer_compare import main, read_sample, split_documents
    assert split_documents("a <|endoftext|>\n b<|endoftext|>  ") == ["a", "b"]
    path = tmp_path / "stories.txt"
    path.write_text("<|endoftext|>".join(SAMPLE))
    train, held_out = read_sample(path, train_chars=4000, eval_chars=2000)
    assert train and held_out and sum(map(len, held_out)) <= 2000
    rows = main(["--text_file", str(path), "--train_chars", "8000", "--eval_chars", "2000", "--vocab_sizes", "300"])
    assert [r.name for r in rows] == ["bytes", "bpe-300", "gpt2"]
    assert "bpe-300" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        read_sample(tmp_path / "missing.txt", 1, 1)
