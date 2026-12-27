"""Every file and folder the book build reads or writes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BOOK_PDF_NAME = "gemma3-tinystories-tutorial.pdf"


@dataclass(frozen=True)
class BookPaths:
    """Locations used by the build, all derived from the repository root.

    Attributes:
        repo: The repository root (the folder that holds ``tutorial/``).
    """

    repo: Path

    @classmethod
    def from_script(cls, script: Path) -> BookPaths:
        """Locate the repository from a script inside ``book/``.

        Args:
            script: Path of a file directly inside ``book/`` or ``book/tools/``.

        Returns:
            The paths for the repository that contains the script.
        """
        resolved = script.resolve()
        book = next(p for p in resolved.parents if p.name == "book")
        return cls(repo=book.parent)

    @property
    def book(self) -> Path:
        """The ``book/`` folder, also the Typst ``--root``."""
        return self.repo / "book"

    @property
    def tutorial(self) -> Path:
        """The folder of Markdown chapters (the single source of truth)."""
        return self.repo / "tutorial"

    @property
    def figures(self) -> Path:
        """The exported Mermaid diagrams (``mermaid-<hash>.svg``)."""
        return self.book / "figures"

    @property
    def diagrams(self) -> Path:
        """The Fletcher drawings of the diagrams (``mermaid-<hash>.typ``)."""
        return self.book / "diagrams"

    @property
    def lua_filter(self) -> Path:
        """The pandoc Lua filter that shapes the Typst output."""
        return self.book / "filters" / "tutorial.lua"

    @property
    def build(self) -> Path:
        """The git-ignored folder for generated files."""
        return self.book / "build"

    @property
    def fonts(self) -> Path:
        """Static font instances cut from the variable fonts."""
        return self.build / "fonts"

    @property
    def chapters(self) -> Path:
        """Generated ``NN-name.typ`` chapter files."""
        return self.build / "chapters"

    @property
    def main(self) -> Path:
        """The generated Typst entry point."""
        return self.build / "main.typ"

    @property
    def pdf(self) -> Path:
        """The finished book."""
        return self.book / BOOK_PDF_NAME

    def chapter_sources(self) -> tuple[Path, ...]:
        """List the tutorial chapters in reading order.

        Returns:
            The ``NN-*.md`` files of ``tutorial/``, sorted by name.

        Raises:
            FileNotFoundError: If the tutorial folder has no chapters.
        """
        sources = tuple(sorted(self.tutorial.glob("[0-9][0-9]-*.md")))
        if not sources:
            raise FileNotFoundError(f"No NN-*.md chapters found in {self.tutorial}")
        return sources
