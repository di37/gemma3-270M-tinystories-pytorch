"""One trainer class per alignment stage, all built on ``BaseTrainer``.

Modules:
    base: ``BaseTrainer`` (config, runtime, seeding, logger, step loop, optimizer helpers).
    sft: ``SFTTrainer`` (04).
    reward: ``RewardModelTrainer`` (05).
    ppo: ``PPOTrainer`` (06).
    grpo: ``GRPOTrainer`` (07).

Import the module you need (``from alignment.trainers.ppo import PPOTrainer``) so a stage never
loads the others.
"""
