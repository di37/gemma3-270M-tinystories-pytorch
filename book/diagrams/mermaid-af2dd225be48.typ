// Chapter 10: one PPO step in PPOTrainer.train_step; sampling, scoring and
// recording run without gradients, then the same rollout drives ppo_epochs
// updates.
// Fletcher drawing of the Mermaid block in tutorial/10-ppo.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  spacing: (9pt, 10pt),

  node((0, 0.5), [Next \ batch_size \ prompts], name: <p>),
  node((1, 0.5), [Policy \ samples \ responses], name: <s>),
  node((2, 0), [Reward model \ scores each \ response], name: <r>),
  node((2, 1), [Old log-probs, \ reference \ log-probs, values], name: <l>),
  node((3, 0.5), [KL-shaped \ per-token \ rewards], name: <k>),
  node((4, 0.5), [GAE \ advantages \ and returns], name: <g>),
  node((5, 0.5), [ppo_epochs \ clipped \ updates], name: <u>),
  node((6, 0.5), [Next step], name: <n>),

  edge(<p>, <s>, "-|>"),
  edge(<s>, <r>, "-|>"),
  edge(<s>, <l>, "-|>"),
  edge(<r>, <k>, "-|>"),
  edge(<l>, <k>, "-|>"),
  edge(<k>, <g>, "-|>"),
  edge(<g>, <u>, "-|>"),
  edge(<u>, <n>, "-|>"),
)
