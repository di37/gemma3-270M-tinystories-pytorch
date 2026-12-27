# The tutorial as a book

`book/` turns the 13 chapters in `tutorial/` (`00-start-here.md` to
`12-evaluation.md`) into one branded PDF,
`book/gemma3-tinystories-tutorial.pdf`, typeset with Typst in the personal
brand style of the context engineering notes (navy, teal and cyan; Libertinus
Serif for text and headings, numbered sections; Fira Code for code; Plus
Jakarta Sans inside the diagrams). The Markdown in `tutorial/` stays the single source of truth:
edit a chapter there and rebuild; never edit the generated Typst.

## Requirements

- [Typst](https://typst.app) 0.14 (`typst --version`). On the first build it
  downloads two packages from Typst Universe: `gentle-clues` 1.2.0 (the Answer
  callouts) and `fletcher` 0.5.8 (the diagrams; 0.5.8 is the newest release
  that supports Typst 0.14).
- [pandoc](https://pandoc.org) 3.x.
- The system `python3` with fontTools: `python3 -m pip install -r book/requirements.txt`.
  The project's `.venv` does not have fontTools, so do not use `.venv/bin/python`
  for the book.
- The fonts Plus Jakarta Sans (upright and italic) and Fira Code installed in
  `~/Library/Fonts` (both free on Google Fonts). Libertinus Serif, the text
  font, is built into Typst.

## Build

From the repository root:

```bash
python3 book/build_book.py          # writes book/gemma3-tinystories-tutorial.pdf
python3 book/build_book.py --png    # also renders every page to book/build/png/ for checking
python3 book/build_book.py --allow-uncaptioned   # work in progress: warn about missing captions
```

By default the build fails if any table or Mermaid diagram has no caption
(see "Captions" below); the message names each chapter and the first line of
every uncaptioned item. `--allow-uncaptioned` builds anyway and prints one
warning per item.

The build has four steps, one class each in `book/builder/`:

1. `StaticFonts` (`fonts.py`): Typst 0.14 renders variable fonts without bold,
   so it cuts static instances (Plus Jakarta Sans at 400/500/600/700, Plus
   Jakarta Sans Italic at 400/700, Fira Code at 400/700) into
   `book/build/fonts/`. They are made once and reused.
2. `ChapterConverter` (`chapters.py`): checks each chapter, then runs
   `pandoc -f gfm -t typst --lua-filter book/filters/tutorial.lua` into
   `book/build/chapters/NN-name.typ`. The filter turns the chapter's opening
   quote into an insight box, `<details>` answers into Answer callouts, links to
   other chapters into internal links, links to repository files into GitHub
   links, each Mermaid block into its diagram, and `**Table:**` /
   `**Figure:**` paragraphs into numbered captions
   (`book/filters/captions.lua`).
3. `BookAssembler` (`assembler.py`): writes `book/build/main.typ` (title page,
   contents, then every chapter). The version on the title page is
   `git describe --always`.
4. `TypstCompiler` (`compiler.py`): `typst compile --root book --font-path
   book/build/fonts --ignore-system-fonts book/build/main.typ
   book/gemma3-tinystories-tutorial.pdf`. System fonts are ignored so that
   Typst cannot pick the variable fonts, which share the same family names.

The look lives in `book/theme/brand.typ`, a copy of the brand file whose header
comment lists every change made for the book, and
`book/theme/brand-dark.tmTheme` (syntax colours on the navy code blocks).
`book/build/` is generated and ignored by git.

## Captions

Every table and every Mermaid diagram needs a caption. Write it as a
paragraph **directly above** the item, starting with `**Table:**` or
`**Figure:**`:

```markdown
**Table:** Size presets and their run times

| Preset | Parameters | Time |
|---|---|---|
| ... | ... | ... |
```

````markdown
**Figure:** How the checkpoints flow between the scripts

```mermaid
flowchart TD
    ...
```
````

On GitHub this reads as a bold label and its caption. In the book the
paragraph disappears and becomes the caption of the item below it:

- numbered per chapter, from the chapter file's `NN`: the second table of
  `04-*.md` is "Table 4.2", the first diagram of `06-*.md` is "Figure 6.1";
- tables carry the caption above, figures below;
- each gets a label, `<tab-04-02>` or `<fig-06-01>`, for cross-references
  from Typst;
- they are collected in the List of Figures and List of Tables after the
  contents (each list appears once the book has at least one entry).

The kind must match: `**Figure:**` above a table is reported as an error.
Code blocks and program output need no caption. Links to a chapter file that
is not in the book (for example while chapters are being renumbered) become
GitHub links, with a warning.

## Diagrams

The diagrams are Mermaid in the Markdown (so GitHub renders them) and Fletcher
in the book (so they are drawn natively by Typst, in the brand fonts and
colours). Each Mermaid block is matched to its drawing by a name made from
its source: `mermaid-<first 12 hex characters of sha1(block text, stripped)>`.
For each block the build uses, in order:

1. `book/diagrams/mermaid-<hash>.typ`, a Fletcher drawing (shared styling in
   `book/diagrams/style.typ`); it must fit the text block (160 mm, about
   453 pt), so break long labels with ` \ ` and, if a left-to-right chain is
   still too wide, wrap it onto a second row (as Figure 8.1 does);
2. `book/figures/mermaid-<hash>.svg`, the Mermaid export, as a fallback;
3. neither: the build stops and names the missing file, so an edited diagram
   can never show a stale picture.

Changing a Mermaid block in `tutorial/` changes its hash, so after an edit:

- update the drawing in `book/diagrams/`: edit the `.typ` file to match the new
  Mermaid source and rename it to the new hash (the build's error message gives
  the name), or
- re-export the SVG and let the book use it until a Fletcher drawing exists:

  ```bash
  python3 book/tools/export_mermaid.py
  ```

  Open <http://127.0.0.1:8766/> in a browser, wait until the tab title starts
  with `DONE` (every entry should read `<name>:201:false`), then stop the
  server with Ctrl-C. The SVGs land in `book/figures/`. The page loads Mermaid
  11 from jsDelivr and renders labels as real SVG text (`htmlLabels: false`),
  which Typst needs.

Delete the old `.typ` or `.svg` of a diagram that no longer exists.
