"""Find the Mermaid diagrams in the tutorial and name their exported SVGs.

A diagram's file name is ``mermaid-<first 12 hex chars of sha1(source)>.svg``
where ``source`` is the fenced block's text with surrounding whitespace
stripped. The Lua filter computes the same name, so editing a diagram in the
Markdown changes its name and the build stops until the diagram is drawn
again: as a Fletcher file ``book/diagrams/<name>.typ`` (preferred) or as an
exported SVG ``book/figures/<name>.svg``.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

HASH_LENGTH = 12
MERMAID_FENCE = re.compile(r"^```mermaid[ \t]*\n(.*?)\n```[ \t]*$", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class MermaidDiagram:
    """One ```` ```mermaid ```` block of a chapter.

    Attributes:
        chapter: The Markdown file the block comes from.
        source: The diagram source, stripped of surrounding whitespace.
    """

    chapter: Path
    source: str

    @property
    def name(self) -> str:
        """The export name without extension, for example ``mermaid-404dcb7373cd``."""
        digest = hashlib.sha1(self.source.encode("utf-8")).hexdigest()
        return f"mermaid-{digest[:HASH_LENGTH]}"

    def svg_path(self, figures: Path) -> Path:
        """Locate this diagram's exported SVG.

        Args:
            figures: The ``book/figures`` folder.

        Returns:
            The path the SVG has (or should have).
        """
        return figures / f"{self.name}.svg"


class MissingDiagramError(RuntimeError):
    """Raised when a Mermaid block has no exported SVG yet."""


def find_diagrams(chapter: Path, markdown: str) -> tuple[MermaidDiagram, ...]:
    """Collect the Mermaid blocks of one chapter.

    Args:
        chapter: The chapter's path, recorded for error messages.
        markdown: The chapter's Markdown text.

    Returns:
        The diagrams in the order they appear.
    """
    return tuple(MermaidDiagram(chapter, match.group(1).strip())
                 for match in MERMAID_FENCE.finditer(markdown))
