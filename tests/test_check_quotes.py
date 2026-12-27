"""tutorial/check_quotes.py: the Python blocks of the chapters must quote the repository's code faithfully."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tutorial"))
import check_quotes  # noqa: E402

SOURCE = '''"""Module docstring."""
import torch


def scale(x: torch.Tensor, factor: float = 2.0,
          clamp: bool = False) -> torch.Tensor:
    """Scales x.

    Args:
        x: Input.
    """
    y = x * factor  # the product
    if clamp:
        y = y.clamp(min=0,
                    max=1)
    return y


def label() -> str:
    return "a # b"
'''


@pytest.fixture
def sources(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "ops.py").write_text(SOURCE)
    (tmp_path / "pkg" / "other.py").write_text("def other():\n    z = 1\n    return z\n")
    return check_quotes.load_sources(tmp_path)


def _texts(code):
    return [[line.text for line in chunk] for chunk in check_quotes.code_chunks(code)]


def test_chunks_ignore_comments_whitespace_and_line_wrapping():
    code = "y = f(a,   # first\n      b)\nz  =  y+1\n"
    assert _texts(code) == [["y=f(a,b)", "z=y+1"]]


def test_chunks_ignore_a_trailing_comma_before_a_closing_bracket():
    assert _texts("y = f(\n    a,\n    b,\n)\n") == _texts("y = f(a, b)\n")


def test_chunks_keep_hash_and_spaces_inside_strings():
    assert _texts('return "a # b"  # trailing\n') == [['return"a # b"']]


def test_chunks_split_at_blank_lines_ellipsis_and_comment_lines():
    code = "a = 1\n\nb = 2\n...\nc = 3\n# a note\nd = 4\n"
    assert _texts(code) == [["a=1"], ["b=2"], ["c=3"], ["d=4"]]


def test_chunk_lines_remember_how_they_were_written():
    line = check_quotes.code_chunks("    y = x * factor  # the product\n")[0][0]
    assert line.shown == "y = x * factor  # the product"


def test_quote_without_type_hints_or_docstring_matches(sources):
    code = ("def scale(x, factor=2.0, clamp=False):\n    y = x * factor\n    if clamp:\n"
            "        y = y.clamp(min=0, max=1)\n    return y\n")
    assert check_quotes.find_source(code, sources).source == "pkg/ops.py"


def test_quote_with_type_hints_matches(sources):
    code = "def scale(x: torch.Tensor, factor: float = 2.0, clamp: bool = False) -> torch.Tensor:\n    y = x * factor\n"
    assert check_quotes.find_source(code, sources).source == "pkg/ops.py"


def test_changed_default_in_a_signature_is_reported(sources):
    match = check_quotes.find_source("def scale(x, factor=3.0, clamp=False):\n    y = x * factor\n", sources)
    assert match.source is None
    assert match.closest == "pkg/ops.py"
    assert [line.shown for line in match.missing] == ["def scale(x, factor=3.0, clamp=False):"]


def test_changed_code_line_is_reported(sources):
    match = check_quotes.find_source("y = x * factor\nreturn y + 1\n", sources)
    assert match.source is None
    assert [line.shown for line in match.missing] == ["return y + 1"]


def test_lines_of_one_chunk_must_be_in_source_order(sources):
    assert check_quotes.find_source("return y\ny = x * factor\n", sources).source is None
    assert check_quotes.find_source("return y\n\ny = x * factor\n", sources).source == "pkg/ops.py"


def test_a_block_must_come_from_one_file(sources):
    assert check_quotes.find_source("y = x * factor\n\nz = 1\n", sources).source is None


def test_sources_skip_tests_book_and_ignored_folders(tmp_path):
    for name in ("pkg/a.py", "pkg/data/b.py", "tests/t.py", "book/c.py", "runs/d.py", "data/e.py", ".venv/f.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1\n")
    assert [s.path for s in check_quotes.load_sources(tmp_path)] == ["pkg/a.py", "pkg/data/b.py"]


def _chapter(tmp_path, body):
    (tmp_path / "tutorial").mkdir(exist_ok=True)
    chapter = tmp_path / "tutorial" / "01-test.md"
    chapter.write_text(body)
    return chapter


def test_chapter_problem_names_the_block_the_file_and_the_line(tmp_path, sources):
    chapter = _chapter(tmp_path, "# T\n\n```python\ny = x * factor\nreturn y + 1\n```\n")
    assert check_quotes.chapter_problems(chapter, sources) == [
        "01-test.md:3: not in pkg/ops.py: return y + 1"]


def test_chapter_block_with_skip_marker_is_not_checked(tmp_path, sources):
    marker = "<!-- skip-check: a sketch, not the project's code -->"
    chapter = _chapter(tmp_path, f"{marker}\n```python\nnothing = like_this()\n```\n")
    assert check_quotes.chapter_problems(chapter, sources) == []


def test_faithful_chapter_has_no_problems(tmp_path, sources):
    chapter = _chapter(tmp_path, "```python\ndef label():\n    return \"a # b\"\n```\n\n```bash\nnot python\n```\n")
    assert check_quotes.chapter_problems(chapter, sources) == []


def test_every_python_block_in_the_tutorial_quotes_the_code():
    assert check_quotes.tutorial_problems(ROOT) == []
