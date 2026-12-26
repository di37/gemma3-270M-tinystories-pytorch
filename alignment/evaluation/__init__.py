"""Comparing the SFT, PPO and GRPO models on held-out prompts (``08_evaluate.py``).

Modules:
    metrics: reward-model-independent metrics (word coverage, distinct-n) and the summary row.
    evaluator: ``Evaluator``, which samples from every checkpoint with the same prompts and seed.
"""
