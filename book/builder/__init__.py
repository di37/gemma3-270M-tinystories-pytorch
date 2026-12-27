"""Build the Markdown tutorial into one branded Typst book (PDF).

The package is split by pipeline step: ``fonts`` (static font instances),
``mermaid`` (diagram naming shared with the export tool), ``chapters``
(Markdown to Typst through pandoc), ``assembler`` (the book's ``main.typ``)
and ``compiler`` (the ``typst compile`` call). ``paths`` holds every location
the steps share, so no step hardcodes a path of its own.
"""
