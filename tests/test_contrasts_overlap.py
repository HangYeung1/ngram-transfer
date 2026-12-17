"""Question bootstrap, paired contrasts, question n-grams, and overlap measurement keys."""

import numpy as np
import pytest

from ngram_transfer.contrasts import paired, question_interval
from ngram_transfer.overlap import is_question_ngram, measurement_key


def test_question_interval_repeats_for_same_seed_and_length() -> None:
    """The same seed and sample length produce the same interval."""
    values = np.array([0.0, 1.0, 0.5, 0.25])
    assert question_interval(values, 300, seed=3) == question_interval(values, 300, seed=3)


def test_question_interval_brackets_the_mean() -> None:
    """The bootstrap interval contains the sample mean."""
    values = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    low, high = question_interval(values, 500)
    assert low <= values.mean() <= high


def test_question_interval_rejects_bad_inputs() -> None:
    """Zero resamples and an empty sample are rejected."""
    with pytest.raises(ValueError, match="n_boot"):
        question_interval(np.array([1.0]), 0)
    with pytest.raises(ValueError, match="at least one"):
        question_interval(np.array([]), 10)


def test_paired_averages_weighted_seeds() -> None:
    """Paired seeds are averaged with their item counts."""
    treated = [{"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 0.0}]
    control = [{"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.0}]
    result = paired([(1, treated), (-1, control)], [0, 1], n_boot=50)
    assert result["estimate"] == 0.75
    assert result["per_seed"] == {0: 1.0, 1: 0.5}
    assert result["n"] == 2


def test_paired_rejects_seed_count_mismatch() -> None:
    """Every seed needs one run."""
    with pytest.raises(ValueError, match="one run per seed"):
        paired([(1, [{"a": 1.0}])], [0, 1], n_boot=10)


def test_paired_rejects_empty_terms() -> None:
    """A contrast needs aligned item ids."""
    with pytest.raises(ValueError, match="matching item IDs"):
        paired([], [0], n_boot=10)


def test_paired_rejects_unknown_subset_ids() -> None:
    """A subset id must occur in the runs."""
    with pytest.raises(ValueError, match="missing from the runs"):
        paired([(1, [{"a": 1.0}])], [0], n_boot=10, subset=["a", "z"])


def test_paired_returns_zero_count_for_empty_subset() -> None:
    """An empty subset reports a zero count."""
    assert paired([(1, [{"a": 1.0}])], [0], n_boot=10, subset=[]) == {"n": 0}


def test_is_question_ngram_requires_every_token_in_question() -> None:
    """An n-gram is a question n-gram only when every token is in the question."""
    in_q = [False, True, True, True, False]
    assert is_question_ngram(in_q, 3, 3)
    assert not is_question_ngram(in_q, 3, 4)
    assert not is_question_ngram(in_q, 4, 2)


def test_is_question_ngram_rejects_ngram_starting_before_position_zero() -> None:
    """An n-gram cannot start before the first token."""
    assert not is_question_ngram([True, True], 0, 2)
    assert is_question_ngram([True, True], 1, 2)


def _cfg(seed: int) -> dict:
    """Build a minimal run config with one seed.

    Args:
        seed: Training seed.

    Returns:
        The config mapping.
    """
    return {"model": {"b": 2, "a": 1}, "train": {"train_path": "t.jsonl", "max_length": 64, "seed": seed}}


def test_measurement_key_depends_on_seed_before_full_coverage() -> None:
    """Before the training file is fully covered, the seed is part of the key."""
    assert measurement_key(_cfg(0), 5, 10) != measurement_key(_cfg(1), 5, 10)
    assert measurement_key(_cfg(0), 5, 10) == measurement_key(_cfg(0), 5, 10)


def test_measurement_key_ignores_seed_and_extra_exposure_after_full_coverage() -> None:
    """After full coverage, extra exposure and the seed do not change the key."""
    assert measurement_key(_cfg(0), 10, 10) == measurement_key(_cfg(1), 25, 10)
    hash(measurement_key(_cfg(0), 10, 10))


def test_measurement_key_ignores_model_key_order() -> None:
    """Model-field order does not change the measurement key."""
    reordered = _cfg(0) | {"model": {"a": 1, "b": 2}}
    assert measurement_key(reordered, 5, 10) == measurement_key(_cfg(0), 5, 10)
