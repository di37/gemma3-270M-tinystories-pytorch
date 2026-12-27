// Chapter 2: one TransformerBlock, the "sandwich" norms and both residuals.
// Fletcher drawing of the second Mermaid block in tutorial/02-architecture.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#let stream(pos, name) = node(pos, [x], name: name, shape: fletcher.shapes.pill, fill: white, width: 34pt, inset: 4pt)
#let plus(pos, name) = node(pos, [*+*], name: name, shape: circle, fill: white, inset: 3pt)

#brand-diagram(
  spacing: (34pt, 11pt),

  stream((0, 0), <x0>),
  node((0, 1), [input_layernorm], name: <n1>),
  node((0, 2), [grouped-query attention], name: <att>),
  node((0, 3), [post_attention_layernorm], name: <n2>),
  plus((0, 4), <add1>),
  node((0, 5), [pre_feedforward_layernorm], name: <n3>),
  node((0, 6), [GeGLU feed-forward], name: <ff>),
  node((0, 7), [post_feedforward_layernorm], name: <n4>),
  plus((0, 8), <add2>),
  stream((0, 9), <x2>),

  edge(<x0>, <n1>, "-|>"),
  edge(<n1>, <att>, "-|>"),
  edge(<att>, <n2>, "-|>"),
  edge(<n2>, <add1>, "-|>"),
  edge(<x0>, (1, 0), (1, 4), <add1>, "-|>", label: note[residual], label-side: left),
  edge(<add1>, <n3>, "-|>"),
  edge(<n3>, <ff>, "-|>"),
  edge(<ff>, <n4>, "-|>"),
  edge(<n4>, <add2>, "-|>"),
  edge(<add1>, (-1, 4), (-1, 8), <add2>, "-|>", label: note[residual], label-side: right),
  edge(<add2>, <x2>, "-|>"),
)
