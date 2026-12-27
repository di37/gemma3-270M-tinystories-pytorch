// Chapter 1: one pre-norm transformer block, as the chapter builds it in
// one_block.py.
// Fletcher drawing of the Mermaid block in tutorial/01-foundations.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#let stream(pos, name) = node(pos, [residual stream x (B, T, d)], name: name,
  shape: fletcher.shapes.pill, fill: white, inset: 4pt)
#let plus(pos, name) = node(pos, [*+*], name: name, shape: circle, fill: white, inset: 3pt)

#brand-diagram(
  spacing: (34pt, 11pt),

  stream((0, 0), <x0>),
  node((0, 1), [norm], name: <n1>),
  node((0, 2), [causal multi-head attention], name: <att>),
  plus((0, 3), <add1>),
  node((0, 4), [norm], name: <n2>),
  node((0, 5), [feed-forward (gated GELU)], name: <ff>),
  plus((0, 6), <add2>),
  stream((0, 7), <x2>),

  edge(<x0>, <n1>, "-|>"),
  edge(<n1>, <att>, "-|>"),
  edge(<att>, <add1>, "-|>"),
  edge(<x0>, (1, 0), (1, 3), <add1>, "-|>", label: note[residual], label-side: left),
  edge(<add1>, <n2>, "-|>"),
  edge(<n2>, <ff>, "-|>"),
  edge(<ff>, <add2>, "-|>"),
  edge(<add1>, (-1, 3), (-1, 6), <add2>, "-|>", label: note[residual], label-side: right),
  edge(<add2>, <x2>, "-|>"),
)
