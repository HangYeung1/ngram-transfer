"""Split sampling: how exclusions change a sampled split."""

from collections.abc import Set

from ngram_transfer.splits import OverlapRule, fit_vectorizer, select_disjoint

WORDS = ["river", "mountain", "planet", "city", "novel", "painter", "element", "island"] * 3
QUESTIONS = [f"Which {word} is number {i}?" for i, word in enumerate(WORDS)]
POOL = [{"id": f"q{i}", "question": q, "aliases": [str(i)]} for i, q in enumerate(QUESTIONS)]


def sample(exclude_ids: Set[str] = frozenset()) -> list[str]:
    """Sample six question ids from the fixed pool.

    Args:
        exclude_ids: Candidate ids to drop before sampling.

    Returns:
        The selected ids, in order.
    """
    vec = fit_vectorizer(QUESTIONS)
    selected, _, _ = select_disjoint(POOL, 6, [], vec, OverlapRule(), seed=595, exclude_ids=exclude_ids)
    return [r["id"] for r in selected]


def test_excluding_an_unselected_candidate_leaves_the_split_unchanged() -> None:
    """Dropping a candidate that was not selected leaves the sample unchanged."""
    base = sample()
    unselected = next(row_id for row in POOL if isinstance(row_id := row["id"], str) and row_id not in base)

    assert sample(frozenset([unselected])) == base


def test_excluding_a_selected_candidate_replaces_only_that_candidate() -> None:
    """Dropping a selected candidate replaces only that position."""
    base = sample()
    replaced = sample(frozenset([base[2]]))

    assert replaced[:2] + replaced[2:5] == base[:2] + base[3:]
    assert replaced[5] not in base
