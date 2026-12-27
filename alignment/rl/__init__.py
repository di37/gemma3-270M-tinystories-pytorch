"""Reinforcement learning from the reward model: sampling, rollouts, PPO and GRPO.

Modules:
    sampling: batched, right-padded generation that stops each row at end-of-text.
    rollout: prompt selection, packing prompts + responses, per-token log-probs, reward scores.
    masked: means and whitening over the response positions only.
    ppo: KL-shaped rewards, GAE, clipped policy and value losses, the PPO update.
    grpo: group-relative advantages, the k3 KL estimate, the GRPO loss and update.
    setup: the prompt pool and the three models every RL run needs.
"""
