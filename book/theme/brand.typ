// ============================================================
// Isham Rashik — Brand Design System for Typst
// Engineering AI with Clarity
// ============================================================
//
// BOOK COPY of my_brand/brand.typ, used by book/build_book.py.
// Differences from the original, and nothing else:
//   1. Fonts: the generic "sans-serif" / "monospace" names are replaced by
//      real families. Text and headings (body-font, display-font) use
//      Libertinus Serif, what the context engineering notes render in
//      (Typst falls back to it for "sans-serif"); code (mono-font) uses Fira
//      Code; diagrams (figure-font) use Plus Jakarta Sans. Body text is 12pt
//      with leading 0.9em, as in those notes. The static Fira Code and Plus
//      Jakarta Sans instances come from book/build/fonts (book/builder/fonts.py).
//   2. Inline code uses highlight() instead of box(), so long inline code
//      can wrap across lines instead of running past the margin.
//   3. Code blocks render through code-block() (language badge header) and
//      blocks with no language or "text" (program output) through the
//      lighter output-block(); both wrap long lines.
//   4. A "BOOK ADDITIONS" section at the end: answer callout, figure helper
//      for diagrams, numbered captioned figures and tables (numbered-figure,
//      "Table 4.2" / "Figure 6.1"), branded table styling (smaller text
//      in wide tables, wrapping inline code in cells, short tables kept on
//      one page and table captions kept with their table), table of
//      contents plus List of Figures / List of Tables, and
//      book-doc(), which wraps branded-doc() for a multi-chapter book
//      (unnumbered chapter headings that start on a new page, sections
//      numbered by chapter: "5.1", "5.1.2").
//   5. Title page: no contact block at the bottom, as in the context
//      engineering notes.
// ============================================================

// --- Fonts (book copy: real family names) ---
// Text and headings: Libertinus Serif, the typeface the context engineering
// notes render in (Typst's built-in serif). Code: Fira Code. Diagrams keep
// their own sans-serif (figure-font), see book/diagrams/style.typ.
#let display-font = "Libertinus Serif"
#let body-font    = "Libertinus Serif"
#let mono-font    = ("Fira Code", "DejaVu Sans Mono")
#let figure-font  = "Plus Jakarta Sans"

// --- External Packages ---
// gentle-clues: Professional callout/admonition boxes
#import "@preview/gentle-clues:1.2.0": *

// fletcher and cetz are imported per-document when needed (see SKILL.md).
// They are NOT imported here because not every document needs diagrams,
// and importing them globally would slow compilation.

// --- Brand Colors ---
#let navy   = rgb("#0B1E3D")
#let blue   = rgb("#1A56DB")
#let teal   = rgb("#0891B2")
#let cyan   = rgb("#06B6D4")
#let mist   = rgb("#BAE6FD")
#let ice    = rgb("#F0F9FF")
#let white  = rgb("#FFFFFF")
#let gray   = rgb("#64748B")
#let light-gray = rgb("#E2E8F0")
#let amber  = rgb("#F59E0B")
#let green  = rgb("#10B981")

// --- Brand Identity ---
#let brand-name       = "Isham Rashik"
#let brand-title      = "AI Engineer"
#let brand-slogan     = "Engineering AI with Clarity"
#let brand-descriptor = "NLP • Computer Vision • Fine-Tuning • RAG • Agentic AI"
#let brand-github     = "github.com/di37"
#let brand-huggingface = "huggingface.co/disham993"
#let brand-linkedin   = "linkedin.com/in/isham-rashik-5a547711b"
#let brand-location   = "Dubai, UAE"

// --- Category Labels ---
#let categories = (
  "NLP", "COMPUTER VISION", "FROM SCRATCH", "FINE-TUNING",
  "RAG SYSTEMS", "AGENTIC AI", "MULTIMODAL", "EVALUATION",
)

// ============================================================
// CUSTOM FUNCTIONS
// ============================================================

// --- Category Badge ---
#let badge(label) = {
  box(
    fill: teal,
    radius: 12pt,
    inset: (x: 10pt, y: 4pt),
    text(font: body-font, size: 8pt, weight: "bold", fill: white, upper(label))
  )
}

// ============================================================
// CALLOUT BOXES — powered by gentle-clues
// ============================================================
// The package provides these ready-to-use clue types:
//
//   #tip[...]         — Tips and best practices (green accent)
//   #info[...]        — Informational notes (blue accent)
//   #warning[...]     — Warnings and cautions (yellow accent)
//   #danger[...]      — Critical danger notices (red accent)
//   #error[...]       — Error messages (red accent)
//   #success[...]     — Success confirmations (green accent)
//   #example[...]     — Worked examples (purple accent)
//   #question[...]    — Questions to consider (cyan accent)
//   #memo[...]        — Notes to remember (blue-gray accent)
//   #abstract[...]    — Summaries/abstracts (teal accent)
//   #conclusion[...]  — Key conclusions (purple accent)
//   #task[...]        — Action items with counter (green accent)
//   #idea[...]        — Ideas and innovations (yellow accent)
//   #quotation[...]   — Block quotes (gray accent)
//   #goal[...]        — Objectives/goals (red accent)
//   #experiment[...]  — Experimental notes (orange accent)
//   #notify[...]      — Notifications (blue accent)
//   #code[...]        — Code-related notes (dark accent)
//
// All support optional title parameter: #tip(title: "Pro Tip")[...]
//
// Custom branded clue using the base function:
//   #clue(title: "Custom", accent-color: teal)[...]

// --- Key Insight Box (custom, brand-specific) ---
// For the most important takeaway in a section. Uses navy background
// with light text for maximum visual weight.
#let insight(body) = {
  block(
    width: 100%,
    breakable: false,
    inset: 14pt,
    fill: navy,
    radius: 4pt,
    text(fill: mist, size: 11pt, style: "italic", body)
  )
}

// --- Branded Code Block (uncaptioned) — colorful header + teal accent + cyan code ---
#let code-block(lang: "python", size: 9pt, body) = {
  align(left,
    block(width: 100%, radius: 4pt, clip: true, stroke: 0.5pt + rgb("#1E3A5F"), {
      set block(spacing: 0pt)
      // Header bar with language badge
      block(width: 100%, fill: rgb("#0F2847"), inset: (x: 14pt, y: 6pt), sticky: true, {
        grid(columns: (auto, 1fr, auto),
          box(fill: teal, radius: 3pt, inset: (x: 8pt, y: 3pt),
            text(font: mono-font, size: 7pt, fill: white, weight: "bold", upper(lang))
          ),
          [],
          text(font: mono-font, size: 7pt, fill: gray)[·  ·  ·],
        )
      })
      // Code body with left accent
      block(width: 100%, fill: navy, inset: (left: 14pt, rest: 12pt), stroke: (left: 3pt + teal), {
        set align(left)
        set text(font: mono-font, size: size)
        set par(leading: 0.65em, justify: false)
        text(fill: cyan, body)
      })
    })
  )
}

// --- Captioned Code Block — colorful header + teal accent + caption at bottom ---
#let branded-code(body, lang: "python", caption: none) = {
  let code-content = block(width: 100%, radius: 4pt, clip: true, stroke: 0.5pt + rgb("#1E3A5F"), {
    // Header bar with language badge
    block(width: 100%, fill: rgb("#0F2847"), inset: (x: 14pt, y: 6pt), {
      grid(columns: (auto, 1fr, auto),
        box(fill: teal, radius: 3pt, inset: (x: 8pt, y: 3pt),
          text(font: mono-font, size: 7pt, fill: white, weight: "bold", upper(lang))
        ),
        [],
        text(font: mono-font, size: 7pt, fill: gray)[·  ·  ·],
      )
    })
    // Code body with left accent
    block(width: 100%, fill: navy, inset: (left: 14pt, rest: 12pt), stroke: (left: 3pt + teal), {
      set align(left)
      set text(font: mono-font, size: 9pt)
      set par(leading: 0.65em)
      text(fill: cyan, body)
    })
  })
  if caption != none {
    align(left, figure(kind: "code", supplement: [Code], code-content, caption: caption))
  } else { code-content }
}

// --- Code sizing (book copy) ---
// Shrinks a code block's font so its longest line fits the width (Fira Code
// glyphs advance 0.615 em; 0.62 leaves a hair of slack), down to
// code-min-size; longer lines then wrap.
#let code-advance = 0.62
#let code-min-size = 7.2pt
#let code-chrome = 30pt          // insets and accent stroke of the code boxes
#let inline-code-box-limit = 28  // longer inline code may wrap across lines
#let fit-code-size(source, width, max-size) = {
  let longest = calc.max(1, ..source.split("\n").map(line => line.clusters().len()))
  calc.max(code-min-size, calc.min(max-size, (width - code-chrome) / (code-advance * longest)))
}

// --- Output Block (book copy) — program output, lighter than code ---
// Used for fenced blocks with no language or "text": what a command prints.
#let output-block(size: 8.5pt, body) = {
  block(
    width: 100%,
    fill: ice,
    radius: 4pt,
    inset: (left: 12pt, rest: 9pt),
    stroke: (left: 3pt + cyan, rest: 0.5pt + mist),
    {
      set align(left)
      set text(font: mono-font, size: size, fill: navy)
      set par(leading: 0.6em, justify: false)
      body
    },
  )
}

// --- Metric Highlight ---
#let metric(label, value, delta: none) = {
  box(
    inset: (x: 12pt, y: 8pt),
    radius: 4pt,
    fill: ice,
    stroke: 1pt + light-gray,
    [
      #text(size: 8pt, fill: gray, upper(label)) \
      #text(size: 18pt, weight: "bold", fill: navy, value)
      #if delta != none {
        text(size: 10pt, fill: teal, [ #delta])
      }
    ]
  )
}

// --- Section Divider ---
#let divider() = {
  v(8pt)
  line(length: 100%, stroke: 1pt + light-gray)
  v(8pt)
}

// --- Brand Footer ---
#let brand-footer() = {
  divider()
  set text(size: 8pt, fill: gray)
  [
    _#brand-name --- #brand-title · #brand-slogan _ \
    _#brand-descriptor _ \
    _#brand-github · #brand-huggingface · #brand-location _
  ]
}

// --- LinkedIn CTA (end-of-document call to action) ---
// Always renders on its own dedicated last page.
#let brand-cta(qr-path: "linkedin-qr.png") = {
  pagebreak()
  v(1fr)
  block(width: 100%, breakable: false, {
    grid(
      columns: (1fr, auto),
      gutter: 20pt,
      {
        text(size: 18pt, weight: "bold", fill: navy)[Follow me for More AI Content]
        v(8pt)
        text(size: 11pt, fill: navy)[If you found these notes useful, connect with me on LinkedIn for more deep dives into Machine Learning, Artificial Intelligence, and Computer Vision.]
        v(12pt)
        link("https://linkedin.com/in/isham-rashik-5a547711b")[
          #text(size: 13pt, weight: "bold", fill: blue)[Isham Rashik on LinkedIn]
        ]
        v(4pt)
        text(size: 9pt, fill: gray)[Scan the QR code or click the link above]
      },
      image(qr-path, width: 100pt),
    )
  })
  v(1fr)
}

// --- Decision Framework ---
#let decision(..items) = {
  block(
    width: 100%,
    breakable: false,
    inset: 12pt,
    fill: ice,
    radius: 4pt,
    stroke: 1pt + light-gray,
    {
      for item in items.pos() {
        [#text(fill: teal, weight: "bold")[If #item.condition] → #text(fill: navy, weight: "bold")[#item.action] — #item.reason \ ]
      }
    }
  )
}

// --- Step List ---
#let steps(..items) = {
  for (i, item) in items.pos().enumerate() {
    block(
      width: 100%,
      inset: (left: 8pt, rest: 6pt),
      [
        #box(
          fill: teal,
          radius: 10pt,
          inset: (x: 7pt, y: 3pt),
          text(size: 8pt, weight: "bold", fill: white, str(i + 1))
        )
        #h(6pt)
        #text(weight: "bold", fill: navy, item.title)
        #if "detail" in item [ — #item.detail]
      ]
    )
  }
}

// --- Results Table ---
#let results-table(headers, ..rows, caption: none) = {
  let tbl = table(
    columns: headers.len(),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { ice } else { white },
    stroke: 0.5pt + light-gray,
    inset: 8pt,
    ..headers.map(h => text(fill: white, weight: "bold", size: 10pt, h)),
    ..rows.pos().flatten().map(cell => text(size: 10pt, cell)),
  )
  if caption != none {
    figure(kind: table, tbl, caption: caption)
  } else { tbl }
}

// --- Comparison Block ---
#let comparison(a-title, a-items, b-title, b-items) = {
  block(breakable: false, width: 100%, grid(
    columns: (1fr, 1fr),
    gutter: 12pt,
    block(
      width: 100%,
      inset: 12pt,
      fill: ice,
      radius: 4pt,
      stroke: 1pt + teal,
      [
        #text(weight: "bold", fill: teal, a-title) \
        #v(4pt)
        #for item in a-items [• #item \ ]
      ]
    ),
    block(
      width: 100%,
      inset: 12pt,
      fill: ice,
      radius: 4pt,
      stroke: 1pt + cyan,
      [
        #text(weight: "bold", fill: cyan, b-title) \
        #v(4pt)
        #for item in b-items [• #item \ ]
      ]
    ),
  ))
}

// --- Branded Table (general-purpose with header styling) ---
#let branded-table(headers, ..rows, caption: none, label: none) = {
  let tbl = table(
    columns: headers.len(),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { ice } else { white },
    stroke: 0.5pt + light-gray,
    inset: 8pt,
    align: (col, row) => if row == 0 { center } else { left },
    ..headers.map(h => text(fill: white, weight: "bold", size: 10pt, h)),
    ..rows.pos().flatten().map(cell => text(size: 10pt, cell)),
  )
  if caption != none {
    figure(kind: table, tbl, caption: caption)
  } else {
    tbl
  }
}

// --- Branded Figure (image with standard styling) ---
#let branded-figure(path, caption: none, width: 80%) = {
  figure(
    image(path, width: width),
    caption: if caption != none { caption } else { none },
  )
}

// --- Appendix Heading Reset ---
#let appendix() = {
  counter(heading).update(0)
  set heading(numbering: "A.1")
}

// ============================================================
// DIAGRAM PRIMITIVES (pure Typst, no packages needed)
// Use these when fletcher/cetz packages are unavailable, or for
// simple flowcharts where full package power isn't needed.
// ============================================================

// A node box for flowchart-style diagrams
// Automatically uses white text on dark backgrounds (navy, blue)
#let flow-node(label, fill-color: ice, border-color: teal, width: 90pt) = {
  let text-color = if fill-color == navy or fill-color == blue or fill-color == rgb("#0B1E3D") or fill-color == rgb("#1A56DB") { white } else { navy }
  box(
    width: width,
    inset: (x: 8pt, y: 6pt),
    fill: fill-color,
    stroke: 1.5pt + border-color,
    radius: 5pt,
    align(center, text(size: 8pt, weight: "bold", fill: text-color, label))
  )
}

// A diamond (decision) node
#let flow-diamond(label, fill-color: rgb("#FEF3C7"), border-color: amber, width: 80pt) = {
  box(
    width: width,
    inset: (x: 6pt, y: 10pt),
    fill: fill-color,
    stroke: 1.5pt + border-color,
    radius: 0pt,
    align(center, text(size: 7.5pt, weight: "bold", fill: navy, label))
  )
}

// Arrow connectors
#let arrow-right(label: none) = {
  h(2pt)
  if label != none {
    stack(dir: ttb, spacing: 2pt,
      text(size: 7pt, fill: gray, label),
      text(size: 12pt, fill: navy)[#sym.arrow.r]
    )
  } else {
    text(size: 12pt, fill: navy)[#sym.arrow.r]
  }
  h(2pt)
}

#let arrow-down(label: none) = {
  v(1pt)
  if label != none {
    align(center, stack(dir: ltr, spacing: 4pt,
      text(size: 12pt, fill: navy)[#sym.arrow.b],
      text(size: 7pt, fill: gray, label),
    ))
  } else {
    align(center, text(size: 12pt, fill: navy)[#sym.arrow.b])
  }
  v(1pt)
}

// Horizontal flow: a row of nodes connected by arrows
#let flow-row(..items) = {
  let elems = items.pos()
  block(breakable: false, width: 100%, align(center, {
    for (i, item) in elems.enumerate() {
      item
      if i < elems.len() - 1 {
        arrow-right()
      }
    }
  }))
}

// A full flowchart container
#let flowchart(body) = {
  block(
    breakable: false,
    width: 100%,
    inset: 16pt,
    fill: white,
    stroke: 0.5pt + light-gray,
    radius: 4pt,
    align(center, body)
  )
}

// Horizontal bar chart using pure Typst
#let bar-chart(bars, max-value: auto, width: 100%) = {
  let actual-max = if max-value == auto {
    bars.fold(0, (acc, b) => calc.max(acc, b.value))
  } else { max-value }
  block(breakable: false, width: width, inset: 8pt, {
    for bar in bars {
      let pct = bar.value / actual-max * 100
      let bar-color = if "color" in bar { bar.color } else { teal }
      grid(
        columns: (80pt, 1fr, 40pt),
        gutter: 6pt,
        align(right, text(size: 8pt, weight: "bold", fill: navy, bar.label)),
        box(width: 100%, {
          box(
            width: pct * 1% * 100%,
            height: 16pt,
            fill: bar-color,
            radius: (right: 3pt),
          )
        }),
        align(left, text(size: 8pt, fill: gray, bar.display)),
      )
      v(4pt)
    }
  })
}

// Three-circle Venn diagram approximation
#let venn-three(a-label, b-label, c-label, center-label: none) = {
  block(breakable: false, width: 100%, inset: 12pt, align(center, {
    grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 0pt,
      {
        grid.cell(colspan: 3, align(center, {
          box(width: 120pt, height: 60pt, fill: rgb("#DBEAFE80"), stroke: 1pt + blue, radius: 50%,
            align(center + horizon, text(size: 8pt, weight: "bold", fill: blue, a-label))
          )
        }))
      },
      align(right, box(width: 120pt, height: 60pt, fill: rgb("#D1FAE580"), stroke: 1pt + green, radius: 50%,
        align(center + horizon, text(size: 8pt, weight: "bold", fill: green, b-label))
      )),
      if center-label != none {
        align(center + horizon, text(size: 7pt, weight: "bold", fill: navy, center-label))
      },
      align(left, box(width: 120pt, height: 60pt, fill: rgb("#FCE7F380"), stroke: 1pt + rgb("#EC4899"), radius: 50%,
        align(center + horizon, text(size: 8pt, weight: "bold", fill: rgb("#EC4899"), c-label))
      )),
    )
  }))
}

// ============================================================
// PAGE SETUP FUNCTION — call this in your document
// ============================================================
#let branded-doc(
  title: "Document Title",
  subtitle: none,
  author: brand-name,
  date: datetime.today().display("[month repr:long] [day], [year]"),
  category: none,
  version: none,
  doc-type: "guide",  // "guide", "report", "readme", "handout", "paper"
  body,
) = {
  // Page setup
  set page(
    paper: "a4",
    margin: (top: 2.5cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm),
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 8pt, fill: gray)
        grid(
          columns: (1fr, 1fr),
          align(left, [_#title _]),
          align(right, [#brand-slogan]),
        )
        v(4pt)
        line(length: 100%, stroke: 0.5pt + light-gray)
      }
    },
    footer: context {
      set text(size: 8pt, fill: gray)
      line(length: 100%, stroke: 0.5pt + light-gray)
      v(4pt)
      grid(
        columns: (1fr, 1fr),
        align(left, [Created by Isham Rashik]),
        align(right, [Page #counter(page).display("1 / 1", both: true)]),
      )
    },
  )

  // Typography
  set text(font: body-font, size: 12pt, fill: navy)
  set par(justify: true, leading: 0.9em)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")

  show heading: set text(font: display-font)

  show heading.where(level: 1): it => {
    v(16pt)
    text(size: 20pt, weight: "bold", fill: navy, it)
    v(2pt)
    line(length: 100%, stroke: 2pt + teal)
    v(8pt)
  }

  show heading.where(level: 2): it => {
    v(12pt)
    text(size: 15pt, weight: "bold", fill: navy, it)
    v(4pt)
  }

  show heading.where(level: 3): it => {
    v(8pt)
    text(size: 12pt, weight: "bold", fill: teal, it)
    v(2pt)
  }

  // Inline code
  show raw.where(block: false): it => {
    if it.text.clusters().len() <= inline-code-box-limit {
      box(fill: ice, inset: (x: 2pt, y: 0pt), outset: (y: 2.5pt), radius: 2pt, it)
    } else {
      // Kept as real text (no substitute spaces or break marks) so that
      // commands copied from the PDF still paste and run.
      highlight(fill: ice, extent: 1pt, top-edge: 0.95em, bottom-edge: -0.3em, radius: 2pt, it)
    }
  }

  // Code blocks
  show raw: set text(font: mono-font, ligatures: false, features: (calt: 0))
  show raw.where(block: true): it => layout(region => {
    let is-output = it.lang == none or it.lang == "text"
    let size = fit-code-size(it.text, region.width, if is-output { 8.5pt } else { 9pt })
    if is-output { output-block(size: size, it) } else { code-block(lang: it.lang, size: size, it) }
  })

  // Links
  show link: it => text(fill: blue, it)

  // Table captions go on TOP, figure/code captions go on BOTTOM
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => {
    text(size: 10pt, fill: gray, {
      text(weight: "bold")[#it.supplement #context it.counter.display(it.numbering):]
      [ ]
      it.body
    })
  }

  // --- Title Page ---
  {
    set page(header: none, footer: none)

    v(1fr)

    if category != none {
      badge(category)
      v(8pt)
    }

    text(font: display-font, size: 28pt, weight: "bold", fill: navy, title)

    if subtitle != none {
      v(4pt)
      text(size: 15pt, fill: teal, subtitle)
    }

    v(16pt)
    line(length: 60%, stroke: 2pt + teal)
    v(16pt)

    text(size: 12pt, fill: navy)[
      *#author* · #brand-title \
      #brand-slogan \
      #brand-descriptor
    ]

    v(8pt)

    set text(size: 9pt, fill: gray)
    if version != none [Version: #version · ]
    [#date]

    v(1fr)

    pagebreak()
  }

  // --- Document Body ---
  body
}

// ============================================================
// BOOK ADDITIONS (book copy only)
// ============================================================

// --- Answer callout for the exercises ---
// The tutorial's <details><summary>Answer</summary> blocks become this.
#let answer(title: "Answer", body) = {
  tip(
    title: title,
    accent-color: teal,
    title-font: display-font,
    breakable: true,
    body,
  )
}

// --- Chapter promise: insight() with readable inline code on navy ---
#let book-insight(body) = {
  show raw.where(block: false): set text(fill: navy, style: "normal")
  insight(body)
}

// --- Diagram figure (a Fletcher diagram or an exported SVG) ---
// Uncaptioned: not numbered, not listed.
#let book-figure(body) = {
  v(4pt)
  figure(kind: image, supplement: none, numbering: none, outlined: false, align(center, body))
  v(4pt)
}

// A short captioned table (under half a page) is kept on one page, so that
// it is never split over a page break. Longer tables still break across
// pages; their caption sticks to the table (book-doc), so it is never left
// alone at the bottom of a page either. The page body is the page minus the
// margins set in branded-doc().
#let keep-together-fraction = 0.5
#let keep-with-caption(fig) = context {
  // page.margin is one relative length when all four sides are equal.
  let side(name) = {
    let m = if type(page.margin) == dictionary { page.margin.at(name) } else { page.margin }
    if type(m) == relative { m.length } else { m }
  }
  let body-height = page.height - side("top") - side("bottom")
  let body-width = page.width - side("left") - side("right")
  if measure(fig, width: body-width).height < keep-together-fraction * body-height {
    block(breakable: false, width: 100%, fig)
  } else {
    fig
  }
}

// --- Numbered, captioned figure or table ---
// The filter numbers items per chapter ("4.2") and passes the finished
// number, so the figure counter itself is not used for display. Tables put
// their caption on top (branded-doc), figures below.
#let numbered-figure(kind: image, number: "", caption: none, label-name: none, body) = {
  let fig = figure(
    kind: kind,
    supplement: if kind == table [Table] else [Figure],
    numbering: _ => number,
    outlined: true,
    caption: caption,
    align(center, body),
  )
  let labelled = if label-name == none { fig } else [#fig#label(label-name)]
  v(4pt)
  if kind == table { keep-with-caption(labelled) } else { labelled }
  v(4pt)
}

// --- Table of contents ---
#let book-outline() = {
  {
    // Chapter entries bold, section entries smaller (contents only).
    show outline.entry.where(level: 1): it => {
      v(9pt, weak: true)
      // No number slot: chapters are unnumbered (see book-doc).
      link(it.element.location(),
        text(font: display-font, weight: "bold", fill: navy, it.indented(none, it.inner())))
    }
    show outline.entry.where(level: 2): set text(size: 10pt, fill: navy)
    outline(
      title: [Contents],
      depth: 2,
      indent: 1.2em,
    )
  }
  // Lists of figures and tables, shown only when the book has any.
  show outline.entry: set text(size: 10pt, fill: navy)
  for (kind, title) in ((image, [List of Figures]), (table, [List of Tables])) {
    context if query(figure.where(kind: kind, outlined: true)).len() > 0 {
      outline(title: title, target: figure.where(kind: kind, outlined: true))
    }
  }
}

// Tables with at least this many columns use smaller text, and may
// hyphenate words that are wider than their column; very wide tables use
// smaller text still.
#let wide-table-columns = 6
#let wide-table-text-size = 8.5pt
#let very-wide-table-columns = 9
#let very-wide-table-text-size = 7.5pt

// --- Section numbers ---
// The heading counter's first value counts chapters from 1; the tutorial's
// chapters start at 0 (00-start-here), hence the "- 1". Chapter headings
// themselves get no number: their text already says "Chapter N".
#let section-number(..levels) = {
  let n = levels.pos()
  if n.len() > 1 { numbering("1.1", n.at(0) - 1, ..n.slice(1)) }
}

// --- Book wrapper ---
// branded-doc() plus what a multi-chapter book needs: chapters (level-1
// headings) start on a new page and carry their own "Chapter N —" text, so
// they are unnumbered; their sections are numbered by chapter ("5.1",
// "5.1.2"; chapters run from 0); tables get the branded-table look.
#let book-doc(..args, body) = {
  show: branded-doc.with(..args)

  set document(title: args.named().at("title", default: none), author: brand-name)
  set heading(numbering: section-number)
  set raw(theme: "brand-dark.tmTheme")
  // A chapter heading is drawn from its text alone: it keeps a numbering (so
  // it steps the counter that section-number() reads) but shows no number
  // and no gap for one. Same look as branded-doc's level-1 heading.
  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    v(16pt)
    block(text(font: display-font, size: 20pt, weight: "bold", fill: navy, it.body))
    v(2pt)
    line(length: 100%, stroke: 2pt + teal)
    v(8pt)
  }

  // Tables: navy header row, ice banding, light grid, smaller text.
  set table(
    fill: (_, y) => if y == 0 { navy } else if calc.even(y) { ice } else { white },
    stroke: 0.5pt + light-gray,
    inset: (x: 6pt, y: 5pt),
  )
  show table: set text(size: 9.5pt)
  show table: set par(justify: false, leading: 0.6em)
  show table: set align(left)
  show table.cell.where(y: 0): set align(center)
  show table.cell.where(y: 0): set text(fill: white, weight: "bold")
  // Wide tables get smaller text and tighter cells, so that numbers (which
  // cannot wrap) fit their columns, and long words may hyphenate.
  show table: it => {
    let n = if type(it.columns) == int { it.columns } else { it.columns.len() }
    if n >= wide-table-columns {
      let size = if n >= very-wide-table-columns { very-wide-table-text-size } else { wide-table-text-size }
      set text(size: size, hyphenate: true)
      set table(inset: (x: 3.5pt, y: 4.5pt))
      it
    } else { it }
  }
  // Inline code in a cell wraps after "_" and "/" instead of overflowing a
  // narrow column (the boxed style of short inline code cannot wrap). It is
  // drawn as plain mono text, so the zero-width break marks only ever appear
  // in table cells; navy keeps it readable on the ice mark in the navy
  // header row too.
  show table: it => {
    show raw.where(block: false): code => highlight(
      fill: ice, extent: 1pt, top-edge: 0.95em, bottom-edge: -0.3em, radius: 2pt,
      text(font: mono-font, fill: navy, hyphenate: false, ligatures: false, features: (calt: 0),
        code.text.replace(regex("[_/]"), m => m.text + "\u{200B}")))
    it
  }
  show figure.where(kind: table): set block(breakable: true)
  // A caption on top (tables) stays on the page where its table starts.
  show figure.caption.where(position: top): it => block(sticky: true, it)
  // Figures are unnumbered and unlisted unless numbered-figure() says so.
  set figure(numbering: none, outlined: false)
  show figure.where(kind: table): set align(left)

  // Lists breathe a little more inside justified prose.
  set list(indent: 4pt, body-indent: 6pt)
  set enum(indent: 4pt, body-indent: 6pt)

  body
}
