// Chapter 3: from the TinyStories dataset to the training batches of Chapter 4.
// Fletcher drawing of the Mermaid block in tutorial/03-tokenizers-and-data.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  spacing: (16pt, 10pt),

  node((0, 0), [TinyStories: \ 2.1M stories], name: <a>),
  node((1, 0), [GPT-2 BPE + \ end-of-text 50256], name: <b>),
  node((2, 0), [train.bin, validation.bin \ (uint16)], name: <c>),
  node((3, 0), [MemmapBatcher: \ random windows], name: <d>),
  node((4, 0), [Gemma 3 model \ (Chapter 4)], name: <e>),

  edge(<a>, <b>, "-|>"),
  edge(<b>, <c>, "-|>"),
  edge(<c>, <d>, "-|>"),
  edge(<d>, <e>, "-|>"),
)
