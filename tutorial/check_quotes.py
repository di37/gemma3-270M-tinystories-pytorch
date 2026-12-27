"""Checks that the Python blocks of the chapters still quote the repository's code.

The chapters explain the project by quoting it: a fenced ``python`` block shows a few lines of, say,
``block/rope.py``. This script fails when such a block no longer matches the file it was taken from,
so a change to the code cannot leave a stale quote behind.

A block is a faithful quote when **one** source file holds every line of it:

* only code is compared: comments, spaces, the way a long line is wrapped and a trailing comma before
  a closing bracket are ignored;
* a ``def`` line may leave out its type hints (``def scale(x, factor=2.0):`` quotes
  ``def scale(x: Tensor, factor: float = 2.0) -> Tensor:``), but not rename or drop a parameter or
  change a default;
* a blank line, a comment line or a ``...`` line splits the block into runs; the lines of a run must
  appear in the file in the same order (lines of the file may be left out between them, e.g. a
  docstring), and the runs themselves may come from anywhere in the file.

A block that is not a quote (a sketch, an example of calling the code) is marked with the comment the
command checker uses, on the line directly above its fence::

    <!-- skip-check: a sketch, not the project's code -->

Source files are every ``.py`` file of the repository outside ``tests/``, ``book/`` and the folders
that hold run outputs. Run from the repository root (it also runs as a test, so CI checks it)::

    .venv/bin/python tutorial/check_quotes.py
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_blocks import discover_chapters, extract_blocks  # noqa: E402

NOT_SOURCE = ("tests", "book", "runs", "data")      # top-level folders that hold no quotable code
ELLIPSIS = "..."
TRIPLE_QUOTES = ('"""', "'''")
OPENING, CLOSING = "([{", ")]}"


@dataclass(frozen=True)
class Line:
    """One logical line of code.

    Attributes:
        text: The code without comments and spaces, a wrapped line joined into one.
        shown: The line as written (its first physical line), for messages.
        number: Its first physical line, from 1.
    """

    text: str
    shown: str
    number: int


@dataclass(frozen=True)
class Source:
    """A source file, ready to be searched.

    Attributes:
        path: Its path from the repository root, e.g. ``block/rope.py``.
        lines: Per logical line, the texts a quote may use (a ``def`` line: with and without type hints).
    """

    path: str
    lines: tuple[frozenset[str], ...]


@dataclass(frozen=True)
class Match:
    """Where a block was found.

    Attributes:
        source: The file that holds the whole block, or ``None``.
        closest: The file that holds most of it (``source`` if found; ``None`` if no line was found).
        missing: The block's lines that ``closest`` lacks or holds in another order.
    """

    source: str | None
    closest: str | None
    missing: tuple[Line, ...]


class _Scanner:
    """Joins physical lines into logical lines, dropping comments and the spaces outside strings."""

    def __init__(self) -> None:
        """Starts outside any string or bracket."""
        self.buffer: list[str] = []
        self.depth = 0                      # open brackets: a line break inside them does not end the line
        self.quote: str | None = None       # the delimiter of the string being read

    def feed(self, physical: str) -> bool:
        """Reads one physical line.

        Args:
            physical: The line, without its line break.

        Returns:
            Whether the logical line is complete.
        """
        i = 0
        while i < len(physical):
            i = self._read_string(physical, i) if self.quote else self._read_code(physical, i)
        if self.quote in TRIPLE_QUOTES:
            self.buffer.append("\n")
            return False
        self.quote = None                   # a one-line string ends with its line
        if self.buffer and self.buffer[-1] == "\\":
            self.buffer.pop()
            return False
        return self.depth == 0

    def _read_string(self, physical: str, i: int) -> int:
        """Copies string characters verbatim; returns the next position."""
        if physical.startswith(self.quote, i):
            self.buffer.append(self.quote)
            i, self.quote = i + len(self.quote), None
            return i
        width = 2 if physical[i] == "\\" else 1
        self.buffer.append(physical[i:i + width])
        return i + width

    def _read_code(self, physical: str, i: int) -> int:
        """Copies one code character (not spaces); returns the next position, the line's end at a comment."""
        char = physical[i]
        if char == "#":
            return len(physical)
        if char in "\"'":
            self.quote = physical[i:i + 3] if physical[i:i + 3] in TRIPLE_QUOTES else char
            self.buffer.append(self.quote)
            return i + len(self.quote)
        if char in OPENING:
            self.depth += 1
        elif char in CLOSING:
            self.depth = max(self.depth - 1, 0)
            if self.buffer and self.buffer[-1] == ",":      # a trailing comma is only formatting
                self.buffer.pop()
        if not char.isspace():
            self.buffer.append(char)
        return i + 1

    def take(self) -> str:
        """Returns the logical line read so far and starts a new one."""
        text, self.buffer = "".join(self.buffer), []
        return text


def logical_lines(physical_lines: list[str]) -> list[Line | None]:
    """The logical lines of some code, ``None`` where a line holds no code.

    Args:
        physical_lines: The code, one entry per line.

    Returns:
        A ``Line`` per logical line; ``None`` for a blank line, a comment line or a ``...`` line.
    """
    scanner, out, start = _Scanner(), [], None
    for number, physical in enumerate(physical_lines, 1):
        start = start or number
        if scanner.feed(physical) or number == len(physical_lines):
            text = scanner.take()
            out.append(Line(text, physical_lines[start - 1].strip(), start) if text and text != ELLIPSIS else None)
            start = None
    return out


def code_chunks(code: str) -> list[list[Line]]:
    """Splits a block into runs of code lines, at blank lines, comment lines and ``...`` lines.

    Args:
        code: The block's text.

    Returns:
        The runs, each a list of logical lines.
    """
    chunks: list[list[Line]] = [[]]
    for line in logical_lines(code.splitlines()):
        if line is None:
            chunks.append([])
        else:
            chunks[-1].append(line)
    return [chunk for chunk in chunks if chunk]


def _blanked(lines: list[str], spans: list[tuple[int, int, int, int]]) -> list[str]:
    """A copy of ``lines`` with every span replaced by spaces.

    Args:
        lines: The physical lines.
        spans: ``(first line, first column, last line, end column)`` of each span, as ``ast`` reports
            them: lines from 1, columns in UTF-8 bytes.

    Returns:
        The new lines (same line count, same byte offsets).
    """
    encoded = [line.encode() for line in lines]
    for first, start, last, end in spans:
        for number in range(first, last + 1):
            raw = encoded[number - 1]
            lo = start if number == first else 0
            hi = end if number == last else len(raw)
            encoded[number - 1] = raw[:lo] + b" " * (hi - lo) + raw[hi:]
    return [raw.decode() for raw in encoded]


def _docstring_spans(tree: ast.Module) -> list[tuple[int, int, int, int]]:
    """The spans of every module, class and function docstring."""
    spans = []
    for node in ast.walk(tree):
        documented = isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        if documented and ast.get_docstring(node, clean=False) is not None:
            first = node.body[0]
            spans.append((first.lineno, first.col_offset, first.end_lineno, first.end_col_offset))
    return spans


def _type_hint_spans(tree: ast.Module) -> list[tuple[int, int, int, int]]:
    """The spans of every parameter annotation (with its colon) and return annotation."""
    spans = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
            if arg is not None and arg.annotation is not None:
                spans.append((arg.lineno, arg.col_offset + len(arg.arg.encode()), arg.end_lineno, arg.end_col_offset))
        if node.returns is not None:
            spans.append((node.returns.lineno, node.returns.col_offset, node.returns.end_lineno,
                          node.returns.end_col_offset))
    return spans


def read_source(path: Path, root: Path) -> Source:
    """Reads one source file: its logical lines without docstrings, ``def`` lines also without type hints.

    Args:
        path: The ``.py`` file.
        root: The repository root.

    Returns:
        The searchable file.
    """
    text = path.read_text()
    tree = ast.parse(text)
    typed = _blanked(text.splitlines(), _docstring_spans(tree))
    untyped = _blanked(typed, _type_hint_spans(tree))
    pairs = zip(logical_lines(typed), logical_lines(untyped), strict=True)
    lines = tuple(frozenset({a.text, b.text.replace(")->:", "):")}) for a, b in pairs if a is not None)
    return Source(path.relative_to(root).as_posix(), lines)


def load_sources(root: Path) -> list[Source]:
    """Every quotable source file of the repository.

    Args:
        root: The repository root.

    Returns:
        The files, sorted by path: all ``.py`` files outside ``NOT_SOURCE`` and hidden folders.
    """
    found = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if parts[0] in NOT_SOURCE or any(part.startswith(".") for part in parts):
            continue
        found.append(read_source(path, root))
    return found


def _missing(chunks: list[list[Line]], source: Source) -> list[Line]:
    """The lines of ``chunks`` that ``source`` lacks, or holds out of order within their run."""
    missing = []
    for chunk in chunks:
        position = 0
        for line in chunk:
            at = next((i for i in range(position, len(source.lines)) if line.text in source.lines[i]), None)
            if at is None:
                missing.append(line)
            else:
                position = at + 1
    return missing


def find_source(code: str, sources: list[Source]) -> Match:
    """Finds the source file a block quotes.

    Args:
        code: The block's text.
        sources: The files to search.

    Returns:
        The match; ``source`` is ``None`` if no single file holds every line of the block.
    """
    chunks = code_chunks(code)
    total = sum(len(chunk) for chunk in chunks)
    best: tuple[list[Line], str | None] = ([line for chunk in chunks for line in chunk], None)
    for source in sources:
        missing = _missing(chunks, source)
        if not missing:
            return Match(source.path, source.path, ())
        if len(missing) < len(best[0]):
            best = (missing, source.path)
    return Match(None, best[1] if len(best[0]) < total else None, tuple(best[0]))


def chapter_problems(chapter: Path, sources: list[Source]) -> list[str]:
    """The stale quotes of one chapter.

    Args:
        chapter: The Markdown file.
        sources: The files to search.

    Returns:
        One message per line that no longer matches, ``<chapter>:<line of the block>: ...``.
    """
    problems = []
    for block in extract_blocks(chapter.read_text(), "python"):
        if block.skip_reason is not None:
            continue
        match = find_source(block.code, sources)
        if match.source is not None:
            continue
        where = f"{chapter.name}:{block.line}"
        if match.closest is None:
            problems.append(f"{where}: quotes no source file (mark a sketch with a skip-check comment)")
        problems.extend(f"{where}: not in {match.closest}: {line.shown}" for line in match.missing if match.closest)
    return problems


def tutorial_problems(root: Path) -> list[str]:
    """The stale quotes of every chapter.

    Args:
        root: The repository root.

    Returns:
        The messages of all chapters, in chapter order.
    """
    sources = load_sources(root)
    chapters = discover_chapters(root / "tutorial")
    return [problem for chapter in chapters for problem in chapter_problems(chapter, sources)]


def main() -> None:
    """Prints every stale quote and exits with status 1 if there is one."""
    problems = tutorial_problems(Path(__file__).resolve().parents[1])
    for problem in problems:
        print(f"[quotes] {problem}")
    if problems:
        raise SystemExit(f"[quotes] {len(problems)} line(s) no longer match the code")
    print("[quotes] every Python block in the chapters matches the code")


if __name__ == "__main__":
    main()
