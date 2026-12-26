"""Evaluation metrics that do not come from the reward model.

The reward model is itself a learned guess, so a policy can learn to please it without writing
better stories ("reward hacking"). Word coverage is checked directly against the prompt: if the RM
score rises while coverage, endings or diversity fall, the policy is gaming the reward model.
"""

from __future__ import annotations

import re

COLUMNS = ("rm_score", "word_coverage", "eos_rate", "mean_length", "distinct_1", "distinct_2")


def word_coverage(story: str, words: list[str]) -> float | None:
    """Fraction of the prompt's required words that appear in the story as whole words.

    Case is ignored; inflections do not count ("ran" does not cover "run").

    Args:
        story: Generated story.
        words: Required words from the prompt.

    Returns:
        A fraction in [0, 1], or ``None`` when the prompt has no words.
    """
    if not words:
        return None
    text = story.lower()
    hits = [re.search(r"\b" + re.escape(w.lower()) + r"\b", text) is not None for w in words]
    return sum(hits) / len(hits)


def distinct_n(texts: list[str], n: int) -> float:
    """Unique n-grams / total n-grams over all texts (whitespace tokens); low = repetitive output.

    Args:
        texts: Generated stories.
        n: n-gram size.

    Returns:
        A fraction in [0, 1] (0 when there are no n-grams).
    """
    ngrams = []
    for text in texts:
        tokens = text.split()
        ngrams += [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


def _mean(values: list[float | None]) -> float | None:
    """Mean of the non-``None`` values, or ``None`` if there are none."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(stories: list[str], words_per_prompt: list[list[str]], ended_with_eos: list[bool], lengths: list[int],
              rm_scores: list[float]) -> dict[str, float | None]:
    """One row of the evaluation table (keys in ``COLUMNS`` order).

    Args:
        stories: Decoded stories, one per prompt.
        words_per_prompt: Required words of each prompt.
        ended_with_eos: Whether each response ended with end-of-text.
        lengths: Response lengths in tokens.
        rm_scores: Reward-model scores.

    Returns:
        ``rm_score``, ``word_coverage``, ``eos_rate``, ``mean_length``, ``distinct_1``, ``distinct_2``.
    """
    return {
        "rm_score": _mean(rm_scores),
        "word_coverage": _mean([word_coverage(s, w) for s, w in zip(stories, words_per_prompt, strict=True)]),
        "eos_rate": _mean([1.0 if e else 0.0 for e in ended_with_eos]),
        "mean_length": _mean(lengths),
        "distinct_1": distinct_n(stories, 1),
        "distinct_2": distinct_n(stories, 2),
    }
