"""Alignment stages built around the pre-trained Gemma 3 model: SFT, reward model, PPO, GRPO, evaluation.

Subpackages:
    data: TinyStories-Instruct records, the prompt template, SFT examples, preference pairs.
    models: ``RewardModel``, ``PolicyWithValue`` and the checkpoint files.
    rl: sampling, rollouts, PPO and GRPO maths.
    trainers: ``BaseTrainer`` and one trainer per stage (scripts 04-07).
    evaluation: metrics and the ``Evaluator`` (script 08).

``cli`` defines every script's command-line arguments. Import submodules directly (e.g.
``from alignment.rl.ppo import gae``); this file stays empty so importing one stage never pulls in
the others.
"""
