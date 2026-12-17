"""Answer normalization and alias-aware exact match and token F1."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Iterable

# ASCII punctuation plus typographic single and double quotes, the acute
# accent, and en and em dashes.
_PUNCT = set(string.punctuation) | {"\u2018", "\u2019", "\u00b4", "\u201c", "\u201d", "\u2013", "\u2014"}
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Normalize an answer string for comparison.

    Applies NFD normalization, lowercases, removes punctuation (including
    typographic quotes and dashes), replaces underscores with spaces, drops the
    articles "a", "an", and "the", and collapses whitespace.

    Args:
        text: Raw answer or question text.

    Returns:
        The normalized string.
    """
    text = unicodedata.normalize("NFD", text)
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = text.replace("_", " ")
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def extract_answer(generation: str) -> str:
    """Extract the answer from a generation: its first line, stripped.

    Every method uses this same rule.

    Args:
        generation: Decoded model output after the prompt.

    Returns:
        The predicted answer.
    """
    return generation.strip().split("\n", 1)[0].strip()


def exact_match(prediction: str, references: Iterable[str]) -> float:
    """Score whether the prediction equals any reference after normalization.

    Args:
        prediction: Predicted answer.
        references: Accepted answers (aliases).

    Returns:
        1.0 on a match, else 0.0.
    """
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(r) for r in references))


def _f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """Compute the bag-of-tokens F1 between two non-empty token lists.

    Args:
        pred_tokens: Predicted tokens.
        ref_tokens: Reference tokens.

    Returns:
        The F1 score, in [0, 1].
    """
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, references: Iterable[str]) -> float:
    """Score the best token-level F1 against any reference.

    Two empty normalized answers count as a perfect match; one empty answer
    scores 0 against that reference.

    Args:
        prediction: Predicted answer.
        references: Accepted answers (aliases).

    Returns:
        The maximum F1 over references, in [0, 1].
    """
    pred = normalize_answer(prediction).split()
    best = 0.0

    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred and not ref_tokens:
            return 1.0
        if not pred or not ref_tokens:
            continue
        best = max(best, _f1(pred, ref_tokens))
    return best


def score(prediction: str, references: Iterable[str]) -> dict[str, float]:
    """Compute exact match and token F1 for one prediction.

    Args:
        prediction: Predicted answer.
        references: Accepted answers (aliases).

    Returns:
        ``{"em": ..., "f1": ...}``.
    """
    refs = list(references)
    return {"em": exact_match(prediction, refs), "f1": token_f1(prediction, refs)}
