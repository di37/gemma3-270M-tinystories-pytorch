"""Evaluation metrics that do not come from the reward model.

The reward model is itself a learned guess, so a policy can learn to please it without writing
better stories ("reward hacking"). Word coverage is checked directly against the prompt: if the RM
score rises while coverage, endings or diversity fall, the policy is gaming the reward model.

Exact match and token F1 (``exact_match``, ``token_f1``) compare a generation with a gold reference
after ``normalize_answer`` (SQuAD normalisation: lowercase, no punctuation, no articles, single
spaces). SFT can report them on held-out examples (``"eval_generate_n"`` in the SFT config).
"""

from __future__ import annotations

import re
import string
from collections import Counter

COLUMNS = ("rm_score", "word_coverage", "eos_rate", "mean_length", "distinct_1", "distinct_2")
_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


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


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation used by ``exact_match`` and ``token_f1``.

    In order: lowercase; delete ASCII punctuation; delete the articles "a", "an", "the" as whole
    words; collapse every run of whitespace (spaces, newlines) to one space and strip both ends.

    Args:
        text: Any text.

    Returns:
        The normalised text, e.g. ``"  The Cat, sat!"`` -> ``"cat sat"``.
    """
    text = text.lower().translate(_PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    """1.0 if the normalised prediction equals the normalised gold text, else 0.0.

    Args:
        prediction: Generated text.
        gold: Reference text.

    Returns:
        1.0 or 0.0.
    """
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    """Harmonic mean of token precision and recall after normalisation (SQuAD definition).

    Tokens are the whitespace-separated words of the normalised texts; overlap counts each token at
    most as often as it occurs in both (a multiset intersection). Two empty texts score 1.0, one
    empty text scores 0.0.

    Args:
        prediction: Generated text.
        gold: Reference text.

    Returns:
        F1 in [0, 1].
    """
    pred_tokens, gold_tokens = normalize_answer(prediction).split(), normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def match_scores(predictions: list[str], golds: list[str]) -> dict[str, float | None]:
    """Mean exact match and token F1 over pairs of texts.

    Args:
        predictions: Generated texts.
        golds: Reference texts, aligned with ``predictions``.

    Returns:
        ``{"exact_match", "token_f1"}``; both ``None`` when there are no pairs.
    """
    pairs = list(zip(predictions, golds, strict=True))
    return {"exact_match": _mean([exact_match(p, g) for p, g in pairs]),
            "token_f1": _mean([token_f1(p, g) for p, g in pairs])}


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
