"""The tutorial checker: block extraction, skip markers, chapter selection and one-session runs."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "tutorial_fixture.md"


def _checker():
    spec = importlib.util.spec_from_file_location("check_tutorial", ROOT / "tutorial" / "check_tutorial.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_tutorial"] = module          # dataclasses look their module up while being built
    spec.loader.exec_module(module)
    return module


def test_only_bash_blocks_are_extracted_in_order_with_their_lines():
    blocks = _checker().extract_blocks(FIXTURE.read_text())
    assert [b.number for b in blocks] == [1, 2, 3]
    assert [b.line for b in blocks] == [5, 18, 29]
    assert blocks[0].code == "GREETING=hello\nSIZE=${SIZE:-small}\ncd tests\n"
    assert all("python blocks" not in b.code and "not a command" not in b.code for b in blocks)


def test_skip_marker_applies_to_the_next_block_only():
    blocks = _checker().extract_blocks(FIXTURE.read_text())
    assert [b.skip_reason for b in blocks] == [None, "needs a GPU", None]


def test_indented_fence_keeps_relative_indentation():
    last = _checker().extract_blocks(FIXTURE.read_text())[-1]
    assert last.code.splitlines() == ['echo "$GREETING from $(basename "$PWD"), size $SIZE"', '  echo "indented"']


def test_marker_must_be_directly_above_and_needs_a_reason():
    checker = _checker()
    assert checker.extract_blocks("<!-- skip-check: x -->\n\n```bash\nls\n```\n")[0].skip_reason is None
    with pytest.raises(ValueError, match="needs a reason"):
        checker.extract_blocks("<!-- skip-check: -->\n```bash\nls\n```\n")
    with pytest.raises(ValueError, match="never closed"):
        checker.extract_blocks("```bash\nls\n")


def test_chapters_are_found_by_name_and_selected_by_prefix(tmp_path):
    checker = _checker()
    for name in ("10-ten.md", "02-two.md", "notes.md", "02b-extra.md"):
        (tmp_path / name).write_text("")
    chapters = checker.discover_chapters(tmp_path)
    assert [c.name for c in chapters] == ["02-two.md", "10-ten.md"]             # NN-*.md only
    assert [c.name for c in checker.select_chapters(chapters, ["10", "02-"])] == ["02-two.md", "10-ten.md"]
    with pytest.raises(SystemExit):
        checker.select_chapters(chapters, ["07"])


def test_the_real_chapters_parse():
    checker = _checker()
    for chapter in checker.discover_chapters(ROOT / "tutorial"):
        checker.extract_blocks(chapter.read_text())


def test_blocks_share_one_session_and_size_is_exported(tmp_path, capsys):
    checker = _checker()
    ok = checker.check_chapter(FIXTURE, ROOT, checker.chapter_env("tiny", None), tmp_path / "logs", timeout=30)
    assert ok
    assert (tmp_path / "logs" / "block_03.log").read_text() == "hello from tests, size tiny\nindented\n"
    assert not (tmp_path / "logs" / "block_02.log").exists()
    assert "skipped: needs a GPU" in capsys.readouterr().out


def test_first_failure_stops_the_chapter_and_shows_the_output(tmp_path, capsys):
    checker = _checker()
    chapter = tmp_path / "01-fail.md"
    chapter.write_text("```bash\necho before\nfalse\necho never\n```\n\n```bash\necho second\n```\n")
    assert not checker.check_chapter(chapter, tmp_path, checker.chapter_env("tiny", None), tmp_path / "logs", 30)
    out = capsys.readouterr().out
    assert "block 1/2 exit status 1" in out and "before" in out and "never" not in out.split("its output")[1]
    assert not (tmp_path / "logs" / "block_02.log").exists()


def test_unset_variables_fail_and_slow_blocks_time_out(tmp_path, capsys):
    checker = _checker()
    chapter = tmp_path / "01-unset.md"
    chapter.write_text("```bash\necho $NOT_SET_ANYWHERE\n```\n")
    assert not checker.check_chapter(chapter, tmp_path, checker.chapter_env("tiny", None), tmp_path / "a", 30)
    chapter.write_text("```bash\nsleep 20\n```\n")
    assert not checker.check_chapter(chapter, tmp_path, checker.chapter_env("tiny", None), tmp_path / "b", 0.5)
    assert "timed out after 0.5 s" in capsys.readouterr().out


def test_list_mode_runs_nothing(capsys):
    assert _checker().main(["--list", "--chapters", "00"]) == 0
    assert "00-start-here.md:" in capsys.readouterr().out


def test_download_mode_uses_a_cache_inside_the_copy(tmp_path):
    checker = _checker()
    env = checker.download_env(tmp_path)
    assert env == {"HF_HOME": str(tmp_path / ".hf_home")}       # never the user's ~/.cache/huggingface


def test_download_mode_needs_fresh(capsys):
    checker = _checker()
    with pytest.raises(SystemExit):
        checker.main(["--download", "--chapters", "00"])
    assert "--download needs --fresh" in capsys.readouterr().err


def test_link_large_data_links_only_existing_files(tmp_path):
    checker = _checker()
    source, target = tmp_path / "src", tmp_path / "dst"
    (source / "data" / "processed_datasets").mkdir(parents=True)
    (source / "data" / "processed_datasets" / "train.bin").write_bytes(b"x")
    target.mkdir()
    checker.link_large_data(source, target)
    assert (target / "data" / "processed_datasets" / "train.bin").is_symlink()
    assert not (target / "data" / "instruct").exists()
