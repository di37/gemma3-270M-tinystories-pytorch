"""Finding the commands in the tutorial's chapters: fenced ``bash`` blocks and their skip markers.

Used by ``check_tutorial.py`` (see its docstring for the marker and how blocks are run). A block is a
fence whose info string is ``bash``; fences of other languages are skipped whole, so a fence line quoted
inside them is never mistaken for a block. A ``<!-- skip-check: <reason> -->`` comment on the line
directly above a block's opening fence marks it as not run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CHAPTER_GLOB = "[0-9][0-9]-*.md"
FENCE = re.compile(r"^(?P<indent>\s{0,3})(?P<fence>`{3,}|~{3,})\s*(?P<info>[^`\s]*)")
SKIP_MARKER = re.compile(r"^\s*<!--\s*skip-check:(?P<reason>.*?)-->\s*$")


@dataclass(frozen=True)
class Block:
    """One fenced ``bash`` block of a chapter.

    Attributes:
        number: Position among the chapter's bash blocks, from 1.
        line: Line of the opening fence in the Markdown file, from 1.
        code: The commands, with the fence's indentation removed.
        skip_reason: The ``skip-check`` reason, or ``None`` if the block runs.
    """

    number: int
    line: int
    code: str
    skip_reason: str | None = None


def _closes(line: str, fence: str) -> bool:
    """Whether ``line`` closes a fence opened with ``fence`` (same character, at least as long, no info)."""
    stripped = line.strip()
    return len(stripped) >= len(fence) and set(stripped) == {fence[0]}


def _dedent(line: str, indent: int) -> str:
    """Removes up to ``indent`` leading spaces (the indentation of the block's fence)."""
    return line[min(indent, len(line) - len(line.lstrip(" "))):]


def extract_blocks(markdown: str, language: str = "bash") -> list[Block]:
    """The fenced blocks of one language, in order, with their skip markers.

    Fences of other languages are skipped whole, so a fence line quoted inside them is not a block.

    Args:
        markdown: The chapter text.
        language: The info string to collect (``"bash"``).

    Returns:
        The blocks.

    Raises:
        ValueError: If a ``skip-check`` marker has no reason or a fence is never closed.
    """
    lines, blocks, i = markdown.splitlines(), [], 0
    while i < len(lines):
        opening = FENCE.match(lines[i])
        if not opening:
            i += 1
            continue
        start, indent, fence = i, len(opening["indent"]), opening["fence"]
        i += 1
        while i < len(lines) and not _closes(lines[i], fence):
            i += 1
        if i == len(lines):
            raise ValueError(f"line {start + 1}: the {fence} fence is never closed")
        if opening["info"] == language:
            marker = SKIP_MARKER.match(lines[start - 1]) if start > 0 else None
            if marker and not marker["reason"].strip():
                raise ValueError(f"line {start}: a skip-check marker needs a reason")
            code = "\n".join(_dedent(line, indent) for line in lines[start + 1:i])
            blocks.append(Block(len(blocks) + 1, start + 1, code + "\n", marker["reason"].strip() if marker else None))
        i += 1
    return blocks


def discover_chapters(tutorial_dir: Path) -> list[Path]:
    """The chapter files, in file-name order.

    Args:
        tutorial_dir: The folder with ``NN-*.md`` files.

    Returns:
        Their paths, sorted by name.
    """
    return sorted(tutorial_dir.glob(CHAPTER_GLOB))


def select_chapters(chapters: list[Path], prefixes: list[str] | None) -> list[Path]:
    """The chapters whose file name starts with one of ``prefixes`` (all of them without prefixes).

    Args:
        chapters: Every chapter, in order.
        prefixes: E.g. ``["05", "07-ppo"]``.

    Returns:
        The selected chapters, still in file-name order.

    Raises:
        SystemExit: If a prefix matches no chapter.
    """
    if not prefixes:
        return chapters
    for prefix in prefixes:
        if not any(c.name.startswith(prefix) for c in chapters):
            raise SystemExit(f"[check] no chapter file starts with {prefix!r}")
    return [c for c in chapters if any(c.name.startswith(p) for p in prefixes)]
