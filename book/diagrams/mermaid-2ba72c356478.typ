// Chapter 11: one GRPO step; every prompt is sampled group_size times and each
// response is judged against its own group instead of a value head.
// Fletcher drawing of the Mermaid block in tutorial/11-grpo.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  spacing: (9pt, 12pt),

  node((0, 0.5), [prompts_per_step \ prompts], name: <p>),
  node((1, 0.5), [Repeat each \ one \ group_size \ times], name: <x>),
  node((2, 0.5), [Policy \ samples one \ response \ per row], name: <s>),
  node((3, 0), [Reward model \ scores each \ response], name: <r>),
  node((4, 0), [Advantage = \ score minus \ group mean, \ over group std], name: <a>),
  node((3.5, 1), [Old and reference \ log-probs], name: <l>),
  node((5, 0.5), [grpo_epochs \ updates: clipped \ surrogate plus \ k3 KL], name: <u>),

  edge(<p>, <x>, "-|>"),
  edge(<x>, <s>, "-|>"),
  edge(<s>, <r>, "-|>"),
  edge(<r>, <a>, "-|>"),
  edge(<s>, <l>, "-|>"),
  edge(<a>, <u>, "-|>"),
  edge(<l>, <u>, "-|>"),
)
