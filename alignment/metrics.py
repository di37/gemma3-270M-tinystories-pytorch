import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Evaluation metrics that do not come from the reward model.
#
# The reward model is itself a learned guess, so a policy can learn to please it without writing
# better stories ("reward hacking"). Word coverage is checked directly against the prompt: if the RM
# score rises while coverage, endings or diversity fall, the policy is gaming the reward model.

import re


def word_coverage(story, words):
    """Fraction of the prompt's required words that appear in the story as whole words, ignoring case.
    Inflections do not count ("ran" does not cover "run"). None when the prompt has no words."""
    if not words:
        return None
    text = story.lower()
    hits = [re.search(r"\b" + re.escape(w.lower()) + r"\b", text) is not None for w in words]
    return sum(hits) / len(hits)


def distinct_n(texts, n):
    """Unique n-grams / total n-grams over all texts (whitespace tokens). Low = repetitive output."""
    ngrams = []
    for text in texts:
        tokens = text.split()
        ngrams += [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(stories, words_per_prompt, ended_with_eos, lengths, rm_scores):
    """One row of the evaluation table."""
    return {
        "rm_score": _mean(rm_scores),
        "word_coverage": _mean([word_coverage(s, w) for s, w in zip(stories, words_per_prompt)]),
        "eos_rate": _mean([1.0 if e else 0.0 for e in ended_with_eos]),
        "mean_length": _mean(lengths),
        "distinct_1": distinct_n(stories, 1),
        "distinct_2": distinct_n(stories, 2),
    }
