"""Alignment data: TinyStories-Instruct records, the prompt template, SFT examples, preference pairs.

Modules:
    instruct: download / parse Instruct files; ``format_prompt`` and the response template.
    sft: SFT examples with response-only labels, batching, ``sft_loss``.
    preferences: chosen / rejected pairs for the reward model.
"""
