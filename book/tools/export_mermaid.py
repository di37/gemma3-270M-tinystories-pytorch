"""Export every Mermaid diagram of the tutorial to an SVG in book/figures/.

The book draws its diagrams with Fletcher (book/diagrams/), and falls back to
these SVGs for any Mermaid block that has no Fletcher file. Mermaid only runs
in a browser, so this script writes an export page and serves it::

    python3 book/tools/export_mermaid.py

Then open http://127.0.0.1:8766/ in a browser, wait until the tab title
starts with "DONE" (each entry reads ``name:HTTP status:uses foreignObject``;
expect ``201`` and ``false``), and stop the server with Ctrl-C. Each SVG is
named ``mermaid-<first 12 hex chars of sha1(stripped source)>.svg``, the name
the book build looks for.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from builder.mermaid import MermaidDiagram, find_diagrams  # noqa: E402
from builder.paths import BookPaths  # noqa: E402

PORT = 8766
MERMAID_MODULE = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs"

# Same initialize options as the page the existing SVGs were exported with:
# real SVG text (no HTML labels) so Typst can render it, brand colours.
EXPORT_SCRIPT = """<script type="module">
import mermaid from "MERMAID_MODULE";
mermaid.initialize({ startOnLoad: false, htmlLabels: false, flowchart: { htmlLabels: false }, theme: "base",
  themeVariables: { primaryColor: "#F0F9FF", primaryBorderColor: "#0891B2", lineColor: "#0B1E3D", primaryTextColor: "#0B1E3D",
                     clusterBkg: "#FFFFFF", clusterBorder: "#0891B2", fontFamily: "Plus Jakarta Sans, sans-serif" } });
const done = [];
for (const el of document.querySelectorAll("pre.mermaid")) {
  const { svg } = await mermaid.render("g" + done.length, el.textContent);
  const r = await fetch("/save/" + el.dataset.name + ".svg", { method: "POST", body: svg });
  done.push(el.dataset.name + ":" + r.status + ":" + svg.includes("foreignObject"));
}
document.title = "DONE " + done.join(" ");
</script>""".replace("MERMAID_MODULE", MERMAID_MODULE)  # noqa: E501


class MermaidExportPage:
    """Builds the browser page that renders and saves every diagram.

    Args:
        paths: The book's file locations.
    """

    def __init__(self, paths: BookPaths) -> None:
        self._paths = paths

    def diagrams(self) -> tuple[MermaidDiagram, ...]:
        """Collect the Mermaid blocks of all chapters, without duplicates.

        Returns:
            The diagrams in chapter order.
        """
        found = tuple(d for chapter in self._paths.chapter_sources()
                      for d in find_diagrams(chapter, chapter.read_text(encoding="utf-8")))
        unique = {d.name: d for d in reversed(found)}
        return tuple(d for d in found if unique.get(d.name) is d)

    def render(self, diagrams: tuple[MermaidDiagram, ...]) -> str:
        """Write the page's HTML.

        Args:
            diagrams: The diagrams to export.

        Returns:
            The complete HTML document.
        """
        blocks = "\n".join(f'<pre class="mermaid" data-name="{d.name}">{html.escape(d.source)}</pre>'
                           for d in diagrams)
        return ('<!doctype html><html><head><meta charset="utf-8"><title>exporting</title></head><body>'
                f"{blocks}\n{EXPORT_SCRIPT}</body></html>\n")

    def write(self, folder: Path) -> tuple[MermaidDiagram, ...]:
        """Write ``index.html`` into ``folder``.

        Args:
            folder: The folder the save server will serve.

        Returns:
            The diagrams on the page.
        """
        diagrams = self.diagrams()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index.html").write_text(self.render(diagrams), encoding="utf-8")
        return diagrams


def main() -> int:
    """Write the export page and serve it until interrupted.

    Returns:
        The process exit code.
    """
    paths = BookPaths.from_script(Path(__file__))
    page_dir = paths.build / "mermaid-export"
    diagrams = MermaidExportPage(paths).write(page_dir)
    if not diagrams:
        print("No Mermaid blocks found in tutorial/*.md; nothing to export.")
        return 0
    paths.figures.mkdir(parents=True, exist_ok=True)
    print(f"{len(diagrams)} diagram(s): " + ", ".join(d.name for d in diagrams))
    print(f"Open http://127.0.0.1:{PORT}/ and wait for the title 'DONE ...'; then press Ctrl-C.")
    server = Path(__file__).with_name("mermaid_save_server.py")
    try:
        return subprocess.run([sys.executable, str(server), str(paths.figures)], cwd=page_dir, check=False).returncode
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
