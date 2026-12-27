"""Compile the generated Typst book to PDF (or PNG pages for checking)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from builder.paths import BookPaths


class TypstCompileError(RuntimeError):
    """Raised when ``typst compile`` exits with an error."""


class TypstCompiler:
    """Runs ``typst compile`` with the book's root and static fonts only.

    System fonts are ignored so that Typst can only pick the static instances
    in ``book/build/fonts`` (the installed variable fonts share their family
    names and would render without bold), plus Typst's embedded fallbacks.

    Args:
        paths: The build's file locations.
    """

    def __init__(self, paths: BookPaths) -> None:
        self._paths = paths

    def command(self, output: Path, extra: tuple[str, ...] = ()) -> list[str]:
        """Build the ``typst compile`` command line.

        Args:
            output: The output file (a ``{p}`` pattern for PNG pages).
            extra: Additional arguments such as ``("--format", "png")``.

        Returns:
            The command as an argument list.
        """
        return [
            "typst", "compile",
            "--root", str(self._paths.book),
            "--font-path", str(self._paths.fonts),
            "--ignore-system-fonts",
            *extra,
            str(self._paths.main), str(output),
        ]

    def compile(self, output: Path | None = None, extra: tuple[str, ...] = ()) -> Path:
        """Compile the book and report Typst's warnings.

        Args:
            output: Where to write; defaults to the book PDF.
            extra: Additional ``typst compile`` arguments.

        Returns:
            The output path.

        Raises:
            TypstCompileError: If Typst reports an error.
        """
        target = output or self._paths.pdf
        result = subprocess.run(self.command(target, extra), capture_output=True, text=True, check=False)
        diagnostics = result.stderr.strip()
        if result.returncode != 0:
            raise TypstCompileError(f"typst compile failed:\n{diagnostics}")
        if diagnostics:
            print(f"[typst] warnings:\n{diagnostics}")
        print(f"[typst] wrote {target}")
        return target
