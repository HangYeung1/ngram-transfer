"""Experiment specs: rejection of bad entries, overlap reports, and paired contrasts."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from ngram_transfer import contrasts, overlap
from ngram_transfer import experiment as E
from ngram_transfer.data import split_path, write_jsonl

BASE = {
    "model": {"engram": {"table_size_per_head": [8, 8]}},
    "train": {"addition_lr": 1.0e-4, "table_lr": 1.0e-4},
}


class Tokenizer:
    """Fixed-id word tokenizer for the overlap fixture."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text: str, **kwargs: object) -> dict[str, list]:
        """Encode known words and record their character spans.

        Args:
            text: Prompt text.
            **kwargs: Ignored tokenizer options.

        Returns:
            ``input_ids`` and ``offset_mapping``.
        """
        words = list(re.finditer(r"\S+", text))
        vocab = {"Question:": 2, "foo": 4, "new": 6, "Answer:": 8}
        return {"input_ids": [vocab[m[0]] for m in words], "offset_mapping": [m.span() for m in words]}


def test_invalid_specs_are_rejected() -> None:
    """Unknown fields and non-float learning rates are rejected."""
    bad_field = {"conditions": [{"group": "g", "model": "0.6b", "arch": "engram", "strategy": "full", "lrr": 1.0e-5}]}
    with pytest.raises(ValueError, match="unknown fields"):
        E.experiment_from("bad_field", bad_field, {}, BASE)

    bad_float = {"conditions": [{"group": "g", "model": "0.6b", "arch": "engram", "strategy": "full", "lr": "5e-6"}]}
    exp = E.experiment_from("bad_float", bad_float, {}, BASE)
    with pytest.raises(ValueError, match="must be a float"):
        E.expand(exp, bad_float["conditions"][0], {})


def test_spec_entry_without_group_is_rejected() -> None:
    """A condition without a group is rejected."""
    spec = {"conditions": [{"model": "0.6b", "arch": "engram", "strategy": "full"}]}
    with pytest.raises(ValueError, match="has no group"):
        E.experiment_from("no_group", spec, {}, BASE)


def test_unseen_question_bigram_hits_exposed_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A question bigram counts as unseen only when its row was not in training.

    Args:
        tmp_path: Directory for the split files.
        monkeypatch: Replaces the tokenizer and model config loaders.
    """
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(overlap.AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace(vocab_size=10))

    write_jsonl(
        split_path("triviaqa_test", tmp_path),
        [
            dict(id="unseen", question="foo new", answer="foo", aliases=["foo"]),
            dict(id="seen", question="foo foo", answer="foo", aliases=["foo"]),
        ],
    )

    train = split_path("triviaqa_train", tmp_path)
    write_jsonl(train, [dict(id="train", question="foo foo", answer="foo", aliases=["foo"])])

    engram = {"layer_ids": [0], "compress_tokenizer": False, "max_ngram_size": 2}
    engram.update(n_head_per_ngram=1, table_size_per_head=[2])
    cfg = {
        "model": {"name": "tiny", "engram": engram},
        "train": {"train_path": str(train), "max_length": 128, "seed": 0},
    }

    report = overlap.run_overlap(cfg, 1, ["triviaqa_test"], tmp_path)["sets"]["triviaqa_test"]
    assert report["items"]["seen"]["unseen"] == 0
    assert report["items"]["unseen"]["unseen"] == 1
    assert report["any_hit_rate"] == report["all_hit_rate"] == report["lookup_hit_rate"] == 1.0

    engram["table_size_per_head"] = [10007]
    report = overlap.run_overlap(cfg, 1, ["triviaqa_test"], tmp_path)["sets"]["triviaqa_test"]
    assert report["any_hit_rate"] == report["all_hit_rate"] == report["lookup_hit_rate"] == 0.0


def test_paired_contrast_aligns_items_and_seeds() -> None:
    """Paired items stay aligned across seeds, including a subset of ids."""
    larger = [{"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}, {"a": 0.0, "b": 1.0}]
    baseline = [{"b": 0.0, "a": 0.0}, {"b": 1.0, "a": 1.0}, {"b": 0.0, "a": 0.0}]
    terms = [(1, larger), (-1, baseline)]
    assert contrasts.paired(terms, (0, 1, 2), 100)["per_seed"] == {0: 0.5, 1: 0.0, 2: 0.5}
    assert contrasts.paired(terms, (0, 1, 2), 100, subset=["b"])["per_seed"] == {0: 0.0, 1: 0.0, 2: 1.0}
