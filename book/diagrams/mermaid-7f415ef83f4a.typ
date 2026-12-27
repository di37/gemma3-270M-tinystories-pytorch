// Chapter 0: the chain of stages, the script that runs each one and the file
// it leaves in runs/tutorial/$SIZE/.
// Fletcher drawing of the first Mermaid block in tutorial/00-start-here.md
// (file name = mermaid-<sha1 of that block>[:12]).
#import "/diagrams/style.typ": *

#brand-diagram(
  spacing: (14pt, 22pt),

  node((1, 0), [TinyStories (Hugging Face)], name: <hf>),
  node((1, 1), [data/processed_datasets/train.bin, validation.bin], name: <bins>),
  node((1, 2), [pretrain/best_model_params.pt], name: <pre>),
  node((2, 2), [data/instruct/TinyStories-Instruct \ (downloaded on first use)], name: <inst>),
  node((1, 3), [sft/sft_model.pt], name: <sft>),
  node((1, 4), [reward_model/reward_model.pt], name: <rm>),
  node((0, 5), [ppo/ppo_policy.pt], name: <ppo>),
  node((2, 5), [grpo/grpo_policy.pt], name: <grpo>),
  node((1, 6), [eval/eval_results.json], name: <ev>),

  edge(<hf>, <bins>, "-|>", label: script[01_data_preparation.py], label-side: left),
  edge(<bins>, <pre>, "-|>", label: script[02_pre_training.py], label-side: left),
  edge(<pre>, <sft>, "-|>", label: script[04_sft.py], label-side: left),
  edge(<inst>, <sft>, "-|>"),
  edge(<sft>, <rm>, "-|>", label: script[05_reward_model.py], label-side: left),
  edge(<sft>, (0, 3), <ppo>, "-|>", label: script[06_ppo.py], label-side: right, label-pos: (1, 50%)),
  edge(<rm>, <ppo>, "-|>"),
  edge(<sft>, (2, 3), <grpo>, "-|>", label: script[07_grpo.py], label-side: left, label-pos: (1, 50%)),
  edge(<rm>, <grpo>, "-|>"),
  edge(<ppo>, (0, 6), <ev>, "-|>", label: script[08_evaluate.py], label-side: left, label-pos: (1, 50%)),
  edge(<grpo>, (2, 6), <ev>, "-|>"),
  edge(<rm>, <ev>, "-|>"),
)
