"""Filter sampled questions so the splits do not overlap."""

from __future__ import annotations

from collections.abc import Iterator, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .scoring import normalize_answer

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_question(q: str) -> str:
    """Normalize a question for duplicate detection, using the answer normalization.

    Args:
        q: Question text.

    Returns:
        The normalized question.
    """
    return normalize_answer(q)


@dataclass(frozen=True)
class OverlapRule:
    """Thresholds that decide when a candidate conflicts with a reference question.

    A candidate conflicts if its similarity to a reference is at least
    ``sim_threshold``, or at least ``answer_sim_threshold`` with a shared
    normalized answer. Exact normalized duplicates always conflict.

    Attributes:
        sim_threshold: Similarity that conflicts on its own.
        answer_sim_threshold: Similarity that conflicts when an answer is shared.
        log_threshold: Similarity from which a pair is logged for inspection.
    """

    sim_threshold: float = 0.85
    answer_sim_threshold: float = 0.5
    log_threshold: float = 0.5


class OverlapIndex:
    """Character n-gram TF-IDF cosine similarity against fixed reference questions."""

    def __init__(self, vectorizer: TfidfVectorizer, refs: list[dict]) -> None:
        """Fit the reference matrix and the exact-question lookup.

        Args:
            vectorizer: Fitted vectorizer from ``fit_vectorizer``.
            refs: Reference rows with ``id``, ``question``, and ``aliases``.
        """
        self.vectorizer = vectorizer
        self.refs = refs
        self.matrix = vectorizer.transform([normalize_question(r["question"]) for r in refs]) if refs else None
        self.exact = {normalize_question(r["question"]): r for r in refs}
        self.answers = [{normalize_answer(a) for a in r["aliases"]} for r in refs]

    def check(self, cands: list[dict], rule: OverlapRule, chunk: int = 4096) -> Iterator[tuple[int, bool, list[dict]]]:
        """Compare candidates against every reference.

        Args:
            cands: Candidate rows with ``id``, ``question``, and ``aliases``.
            rule: Conflict and logging thresholds.
            chunk: Candidates per similarity matrix product.

        Yields:
            ``(candidate index, conflicts, logged pairs)`` for every candidate, in order.
        """
        if self.matrix is None:
            for i in range(len(cands)):
                yield i, False, []
            return

        for start in range(0, len(cands), chunk):
            block = cands[start : start + chunk]
            vecs = self.vectorizer.transform([normalize_question(c["question"]) for c in block])
            sims = (vecs @ self.matrix.T).toarray()
            for j, c in enumerate(block):
                conflict, pairs = self._compare(c, sims[j], rule)
                yield start + j, conflict, pairs

    def _compare(self, cand: dict, row: np.ndarray, rule: OverlapRule) -> tuple[bool, list[dict]]:
        """Decide one candidate's conflict and list its logged pairs.

        Args:
            cand: Candidate row.
            row: The candidate's similarity to every reference.
            rule: Conflict and logging thresholds.

        Returns:
            Whether the candidate conflicts, and its pairs at or above the logging threshold.
        """
        c_answers = {normalize_answer(a) for a in cand["aliases"]}
        conflict = normalize_question(cand["question"]) in self.exact
        pairs = []

        for h in np.nonzero(row >= rule.log_threshold)[0]:
            shared = bool(c_answers & self.answers[h])
            hit_conflict = row[h] >= rule.sim_threshold or (row[h] >= rule.answer_sim_threshold and shared)
            conflict |= hit_conflict

            ref = self.refs[h]
            pair = {"candidate_id": cand["id"], "candidate": cand["question"]}
            pair |= {"reference_id": ref["id"], "reference": ref["question"]}
            pair |= {"similarity": round(float(row[h]), 4), "shared_answer": shared, "excluded": bool(hit_conflict)}
            pairs.append(pair)

        return bool(conflict), pairs


def fit_vectorizer(texts: list[str]) -> TfidfVectorizer:
    """Fit the character n-gram TF-IDF vectorizer used for overlap checks.

    Args:
        texts: Every question that will be compared, before normalization.

    Returns:
        A fitted scikit-learn ``TfidfVectorizer`` over ``char_wb`` 3- to 5-grams.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    vec.fit([normalize_question(t) for t in texts])
    return vec


def seeded_order(n: int, seed: int) -> np.ndarray:
    """Return a seeded permutation of ``range(n)``.

    Args:
        n: Number of items.
        seed: NumPy generator seed.

    Returns:
        The permuted indices.
    """
    return np.random.default_rng(seed).permutation(n)


def select_disjoint(
    pool: list[dict],
    n: int,
    refs: list[dict],
    vectorizer: TfidfVectorizer,
    rule: OverlapRule,
    seed: int,
    exclude_ids: Set[str] = frozenset(),
) -> tuple[list[dict], list[dict], list[dict]]:
    """Sample ``n`` pool items that do not overlap the references or each other.

    The pool is permuted once by ``seed`` and then filtered, so excluding one
    item replaces it without reshuffling every other selection.

    Args:
        pool: Candidate rows.
        n: Number of items to select.
        refs: Reference rows that selected items must not overlap.
        vectorizer: Fitted vectorizer from ``fit_vectorizer``.
        rule: Overlap thresholds.
        seed: Permutation seed.
        exclude_ids: Candidate IDs to skip without checking.

    Returns:
        ``(selected, excluded candidates with reasons, logged similarity pairs)``.

    Raises:
        ValueError: If fewer than ``n`` items survive filtering.
    """
    order = [pool[i] for i in seeded_order(len(pool), seed)]
    order = [r for r in order if r["id"] not in exclude_ids]
    index = OverlapIndex(vectorizer, refs)

    selected, excluded, log = [], [], []
    seen_q: set[str] = set()

    # Check in chunks so the search stops shortly after reaching n.
    step = max(4096, n // 4)
    for pos in range(0, len(order), step):
        if len(selected) >= n:
            break

        block = order[pos : pos + step]
        for j, conflict, pairs in index.check(block, rule):
            if len(selected) >= n:
                break

            c = block[j]
            log.extend(pairs)
            nq = normalize_question(c["question"])
            if conflict or nq in seen_q:
                reason = "overlap" if conflict else "duplicate_in_partition"
                excluded.append({"id": c["id"], "question": c["question"], "reason": reason})
                continue

            seen_q.add(nq)
            selected.append(c)

    if len(selected) < n:
        raise ValueError(f"only {len(selected)} of {n} items available after filtering")
    return selected, excluded, log
