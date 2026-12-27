"""Build tutorial/*.md into one branded PDF: book/gemma3-tinystories-tutorial.pdf.

Run from the repository root with the system Python (it needs fontTools,
which the project's .venv does not have)::

    python3 book/build_book.py            # the PDF
    python3 book/build_book.py --png      # also PNG pages in book/build/png/
    python3 book/build_book.py --allow-uncaptioned   # work in progress

Steps: static fonts, Markdown to Typst (pandoc + Lua filter), main.typ,
typst compile. See book/README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from builder.assembler import BookAssembler  # noqa: E402
from builder.chapters import ChapterConverter  # noqa: E402
from builder.compiler import TypstCompiler, TypstCompileError  # noqa: E402
from builder.fonts import StaticFonts  # noqa: E402
from builder.mermaid import MissingDiagramError  # noqa: E402
from builder.paths import BookPaths  # noqa: E402

PNG_PPI = "80"


class BookBuilder:
    """Runs the build steps in order.

    Args:
        paths: The build's file locations.
        allow_uncaptioned: Build even if tables or diagrams lack a caption.
    """

    def __init__(self, paths: BookPaths, allow_uncaptioned: bool = False) -> None:
        self._paths = paths
        self._allow_uncaptioned = allow_uncaptioned

    def build(self, png: bool = False) -> Path:
        """Build the PDF, and optionally PNG pages for visual checks.

        Args:
            png: Also render every page to ``book/build/png/page-N.png``.

        Returns:
            The path of the PDF.
        """
        StaticFonts(self._paths.fonts).ensure()
        chapters = ChapterConverter(self._paths, self._allow_uncaptioned).convert_all()
        BookAssembler(self._paths).write(chapters)
        compiler = TypstCompiler(self._paths)
        pdf = compiler.compile()
        if png:
            pages = self._paths.build / "png"
            pages.mkdir(parents=True, exist_ok=True)
            for stale in pages.glob("page-*.png"):
                stale.unlink()
            compiler.compile(pages / "page-{p}.png", ("--format", "png", "--ppi", PNG_PPI))
        return pdf


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and build the book.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        The process exit code: 0 on success, 1 on a build error.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--png", action="store_true", help="also render PNG pages into book/build/png/")
    parser.add_argument("--allow-uncaptioned", action="store_true",
                        help="warn about tables/diagrams without a caption paragraph instead of failing")
    args = parser.parse_args(argv)
    try:
        BookBuilder(BookPaths.from_script(Path(__file__)), args.allow_uncaptioned).build(png=args.png)
    except (MissingDiagramError, TypstCompileError, RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"[book] build failed: {error}", file=sys.stderr)
        return 1
    except ImportError as error:
        print(f"[book] {error}. Install fontTools for this Python: python3 -m pip install -r "
              "book/requirements.txt", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
