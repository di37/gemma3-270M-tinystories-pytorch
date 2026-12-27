// Chapter 8: how one Instruct record becomes the loss of one SFT example.
// Fletcher drawing of the Mermaid block in tutorial/08-sft.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

// The Mermaid chain runs left to right through eight steps, too wide for the
// page in one row, so it wraps: the first row ends at build_sft_example and
// the second row (collate_sft onwards) continues left to right below it.
// Row 2 is empty: the wrap arrow runs along it.
#brand-diagram(
  spacing: (12pt, 9pt),

  node((0, 0.5), [Raw record \ fields in \ any order], name: <r>),
  node((1, 0.5), [parse_record \ words, features, \ summary, story], name: <p>),
  node((2, 0), [format_prompt \ Write a story. … \ Story:], name: <fp>),
  node((2, 1), [encode_response \ space + story + \ id 50256], name: <fr>),
  node((3, 0.5), [build_sft_example \ labels -100 on \ the prompt], name: <e>),
  node((1, 3), [collate_sft \ right-pad with 50256, \ labels -100], name: <c>),
  node((2, 3), [Gemma3Model \ logits], name: <m>),
  node((3, 3), [sft_loss \ shift by one, \ ignore -100], name: <l>),

  edge(<r>, <p>, "-|>"),
  edge(<p>, <fp>, "-|>"),
  edge(<p>, <fr>, "-|>"),
  edge(<fp>, <e>, "-|>"),
  edge(<fr>, <e>, "-|>"),
  edge(<e>, (3, 2), (1, 2), <c>, "-|>"),
  edge(<c>, <m>, "-|>"),
  edge(<m>, <l>, "-|>"),
)
