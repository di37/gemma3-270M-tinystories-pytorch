// Chapter 2: the path one batch takes through Gemma3Model.
// Fletcher drawing of the first Mermaid block in tutorial/02-architecture.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  // Rows 1, 6 and 8 stay empty: they leave room for the group titles.
  spacing: (10pt, 11pt),

  node((0, 0), [token ids (B, T)], name: <ids>),
  node((0, 2), [tok_emb, then multiply by sqrt(640) = 25.3], name: <emb>),
  node((0, 3), [x (B, T, 640)], name: <x>),
  node((0, 4), align(center)[18 x TransformerBlock: layers 1-5 sliding, 6 global, \ 7-11 sliding, 12 global, 13-17 sliding, 18 global], name: <blocks>),
  node((0, 5), [final_norm (RMSNorm)], name: <norm>),
  node((0, 7), [out_head (Linear 640 → 50,257)], name: <head>),
  node((0, 9), [logits (B, T, 50257)], name: <logits>),

  spacer((0, 2), 300pt, <hs-span>),
  spacer((0, 7), 260pt, <lg-span>),
  group((<hs-span>, <emb>, <x>, <blocks>, <norm>), [hidden_states(input_ids)], name: <hs>),
  group((<lg-span>, <head>), [logits(hidden)], name: <lg>),

  edge(<ids>, <emb>, "-|>"),
  edge(<emb>, <x>, "-|>"),
  edge(<x>, <blocks>, "-|>"),
  edge(<blocks>, <norm>, "-|>"),
  edge(<norm>, <head>, "-|>"),
  edge(<head>, <logits>, "-|>"),
)
