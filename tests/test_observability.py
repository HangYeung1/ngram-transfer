"""Run traces keep failed attempts and publish completed outputs."""

import json
from pathlib import Path

import pytest

from ngram_transfer.observability import RunTrace, publish_file


def test_failed_attempt_preserves_partial_predictions(tmp_path: Path) -> None:
    """A failed attempt keeps its partial predictions, and the retry publishes its own.

    Args:
        tmp_path: Directory that holds both traces.

    Raises:
        RuntimeError: Raised inside the first attempt so the trace records a failure.
    """
    with pytest.raises(RuntimeError, match="interrupted"):
        with RunTrace(tmp_path, "evaluate", model="test") as first:
            with first.predictions("nq.jsonl") as (partial, save):
                save([{"id": "example", "raw": "first attempt"}])
                raise RuntimeError("interrupted")

    with RunTrace(tmp_path, "evaluate", model="test") as second:
        with second.predictions("nq.jsonl") as (complete, save):
            save([{"id": "example", "raw": "second attempt"}])
        publish_file(complete, tmp_path / "nq.jsonl")

    assert json.loads(partial.read_text())["raw"] == "first attempt"
    assert json.loads((tmp_path / "nq.jsonl").read_text())["raw"] == "second attempt"
    for attempt, outcome in ((first, "failed"), (second, "completed")):
        events = [json.loads(line) for line in (attempt.path / "events.jsonl").read_text().splitlines()]
        assert [event["event"] for event in events] == ["started", "prediction_batch", outcome]


def test_predictions_refuse_to_overwrite_an_existing_file(tmp_path: Path) -> None:
    """Opening an existing prediction file raises, and the original contents stay.

    Args:
        tmp_path: Directory that holds the trace.
    """
    with RunTrace(tmp_path, "evaluate") as trace:
        with trace.predictions("nq.jsonl") as (path, save):
            save([{"id": "example", "raw": "kept"}])

        with pytest.raises(FileExistsError):
            with trace.predictions("nq.jsonl"):
                pass

    assert json.loads(path.read_text())["raw"] == "kept"
