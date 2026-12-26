"""Models built on the pre-trained ``Gemma3Model`` and their checkpoint files.

Modules:
    heads: the scalar head shared by the reward model and the PPO value head.
    reward_model: ``RewardModel`` and the Bradley-Terry loss.
    policy: ``PolicyWithValue``, the PPO policy with its value head.
    checkpoints: building, loading and saving the stage checkpoints in ``data/models/``.
"""
