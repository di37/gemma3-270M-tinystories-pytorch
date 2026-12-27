// Chapter 7: one MoE feed-forward layer; the router picks two experts per
// token and mixes their outputs.
// Fletcher drawing of the Mermaid block in tutorial/07-mixture-of-experts.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#let experts = range(4)
#let expert(i) = label("e" + str(i))

#brand-diagram(
  spacing: (24pt, 7pt),

  node((0, 2.5), [Hidden states \ (B, T, D), flattened \ to N tokens], name: <x>),
  node((1, 2.5), [TopKRouter: \ logits = W x, \ pick top 2 experts \ per token], name: <r>),
  node((2, 0), [Mixing weights: \ softmax over the \ 2 chosen logits], name: <w>),
  ..experts.map(i => node((2, i + 1), [Expert #i: \ gated GELU MLP], name: expert(i))),
  node((2, 5), [Load-balancing loss \ and z-loss, added to \ the training loss], name: <l>),
  node((3, 2.5), [Weighted sum \ per token], name: <s>),
  node((4, 2.5), [Output \ (B, T, D)], name: <y>),

  edge(<x>, <r>, "-|>"),
  edge(<r>, (1, 0), <w>, "-|>"),
  ..experts.map(i => edge(<r>, expert(i), "-|>")),
  ..experts.map(i => edge(expert(i), <s>, "-|>")),
  edge(<w>, (3, 0), <s>, "-|>"),
  edge(<s>, <y>, "-|>"),
  edge(<r>, (1, 5), <l>, "-|>"),
)
