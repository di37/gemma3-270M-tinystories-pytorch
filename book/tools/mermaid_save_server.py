"""Static server that also saves POSTed SVGs to the figures folder (local diagram export only).

Started by ``export_mermaid.py`` as ``python3 mermaid_save_server.py <figures dir>``
from the folder holding the export page.
"""

from __future__ import annotations

import http.server
import sys
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8766
SAVE_PREFIX = "/save/"


def make_handler(figures: Path) -> type[http.server.SimpleHTTPRequestHandler]:
    """Build a request handler that serves files and saves diagram SVGs.

    Args:
        figures: The folder the POSTed SVGs are written to.

    Returns:
        The handler class for ``ThreadingHTTPServer``.
    """

    class SaveHandler(http.server.SimpleHTTPRequestHandler):
        """Serves the export page and writes ``POST /save/mermaid-<hash>.svg``."""

        def do_POST(self) -> None:  # noqa: N802 (name required by BaseHTTPRequestHandler)
            """Save one SVG; reject any other path with 400."""
            name = Path(self.path).name
            if not (self.path.startswith(SAVE_PREFIX) and name.startswith("mermaid-") and name.endswith(".svg")):
                self.send_error(400)
                return
            length = int(self.headers["Content-Length"])
            (figures / name).write_bytes(self.rfile.read(length))
            self.send_response(201)
            self.end_headers()

    return SaveHandler


def main(argv: list[str]) -> int:
    """Serve the current folder until interrupted.

    Args:
        argv: Command-line arguments without the program name: the figures folder.

    Returns:
        The process exit code.
    """
    if len(argv) != 1:
        print("usage: mermaid_save_server.py <figures dir>", file=sys.stderr)
        return 2
    http.server.ThreadingHTTPServer((HOST, PORT), make_handler(Path(argv[0]))).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
