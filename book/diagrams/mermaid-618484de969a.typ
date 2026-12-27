// Chapter 0: the reading order of the chapters; an arrow means "uses what the
// earlier chapter built or wrote".
// Fletcher drawing of the second Mermaid block in tutorial/00-start-here.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#let chapters = (
  [0 Start here: setup, presets, checker],
  [1 Foundations: attention from first principles],
  [2 The Gemma 3 architecture],
  [3 Tokenizers and data: train.bin, validation.bin],
  [4 Pre-training: pretrain/],
  [5 Generating stories],
  [6 KV cache, rolling buffer, attention sinks],
  [7 Mixture of Experts: moe/ (side branch)],
  [8 Supervised fine-tuning: sft/],
  [9 The reward model: reward_model/],
  [10 RLHF with PPO: ppo/],
  [11 RLHF with GRPO: grpo/],
  [12 Evaluation and the full runs: eval/],
)

// Chapter 7 is a side branch off chapter 4; every other chapter sits in the
// main column, one row each, in reading order.
#let position(n) = if n == 7 { (1, 5) } else if n < 7 { (0, n) } else { (0, n - 1) }
#let chapter(n) = label("c" + str(n))
#let main-line = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12)

#brand-diagram(
  spacing: (20pt, 9pt),

  ..chapters.enumerate().map(((n, body)) => node(position(n), body, name: chapter(n))),
  ..main-line.zip(main-line.slice(1)).map(((a, b)) => edge(chapter(a), chapter(b), "-|>")),
  edge(chapter(4), (1, 4), chapter(7), "-|>"),
)
