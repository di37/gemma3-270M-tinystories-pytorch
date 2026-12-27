// Chapter 9: the reward model reads the whole sequence and scores the hidden
// state of its last real token.
// Fletcher drawing of the Mermaid block in tutorial/09-reward-model.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  spacing: (9pt, 12pt),

  node((0, 0), [prompt + story \ + end-of-text \ right-padded \ with 50256], name: <s>),
  node((1, 0), [Gemma 3 \ backbone from \ the SFT \ checkpoint], name: <b>),
  node((2, 0), [hidden_states \ one vector \ per position], name: <h>),
  node((2, 1), [attention mask \ 1 real, 0 padding], name: <m>),
  node((3, 0), [pool_last \ vector at the \ last real \ token], name: <p>),
  node((4, 0), [Linear(emb_dim, 1) \ in float32], name: <l>),
  node((5, 0), [reward \ one number], name: <r>),

  edge(<s>, <b>, "-|>"),
  edge(<b>, <h>, "-|>"),
  edge(<m>, <p>, "-|>"),
  edge(<h>, <p>, "-|>"),
  edge(<p>, <l>, "-|>"),
  edge(<l>, <r>, "-|>"),
)
