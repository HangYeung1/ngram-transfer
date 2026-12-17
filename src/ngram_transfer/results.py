"""Read published per-question scores from run directories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import read_jsonl

Scores = dict[str, float]  # question key -> score


def unique_ids(rows: list[dict]) -> list[str]:
    """Return question keys that are unique within a prediction file.

    HellaSwag's ``ind`` is not unique in the validation split (433 repeats), and
    prediction files keep input order, so suffixing the k-th repeat with ``#k``
    pairs the same occurrence across runs.

    Args:
        rows: Prediction rows with an ``id`` key, in file order.

    Returns:
        One key per row: the ID, or ``<id>#<k>`` for its k-th repeat.
    """
    seen: dict[str, int] = {}
    out = []
    for r in rows:
        k = seen.get(r["id"], 0)
        seen[r["id"]] = k + 1
        out.append(r["id"] if k == 0 else f"{r['id']}#{k}")
    return out


def resolve_run(path: str | Path) -> Path:
    """Follow a ``reused.json`` pointer to the run that holds the results.

    Args:
        path: Run directory.

    Returns:
        The run named in ``reused.json``, or ``path`` itself.
    """
    run = Path(path)
    reused = run / "reused.json"
    return Path(json.loads(reused.read_text())["run"]) if reused.exists() else run


def predictions_path(run: str | Path, set_name: str, checkpoint: str | None = None) -> Path:
    """Locate a run's prediction file for one evaluation set.

    Args:
        run: Run directory; ``reused.json`` is followed.
        set_name: Prediction file stem, such as ``nq`` or ``nq_bypass``.
        checkpoint: Evaluation directory name, or None for the selected checkpoint.

    Returns:
        The prediction file path (which may not exist).
    """
    run = resolve_run(run)
    if checkpoint is None:
        checkpoint = Path(json.loads((run / "result.json").read_text())["best"]["checkpoint"]).stem
    return run / "eval" / checkpoint / f"{set_name}.jsonl"


def run_scores(run: str | Path, set_name: str, metric: str, checkpoint: str | None = None) -> Scores:
    """Read one metric per question from a run.

    Args:
        run: Run directory; ``reused.json`` is followed.
        set_name: Prediction file stem.
        metric: Score field, such as ``em`` or ``acc_norm``.
        checkpoint: Evaluation directory name, or None for the selected checkpoint.

    Returns:
        Question key to score.
    """
    rows = read_jsonl(predictions_path(run, set_name, checkpoint))
    return {k: r[metric] for k, r in zip(unique_ids(rows), rows, strict=True)}


def load_cell(
    root: Path, cell: str, lr: str, set_name: str, metric: str, checkpoint: str | None = None
) -> dict[int, Scores]:
    """Read one metric per question for every evaluated seed of a cell.

    Args:
        root: Directory that holds the cell directories.
        cell: Cell directory name, such as ``engram_lora``.
        lr: Learning rate as written on the command line. Runs are found as
            ``lr<float(lr):g>_seed*``.
        set_name: Prediction file stem.
        metric: Score field.
        checkpoint: Evaluation directory name, or None for each run's selected checkpoint.

    Returns:
        ``{seed: scores}``. Seeds without that evaluation are skipped.

    Raises:
        FileNotFoundError: If no seed of the cell has that evaluation.
    """
    seeds = {}
    for run in sorted((root / cell).glob(f"lr{float(lr):g}_seed*")):
        if predictions_path(run, set_name, checkpoint).exists():
            seeds[int(run.name.rsplit("seed", 1)[1])] = run_scores(run, set_name, metric, checkpoint)

    if not seeds:
        raise FileNotFoundError(f"no evaluated runs for {cell} at lr={lr} on {set_name}")

    return seeds


def seed_mean(seeds: dict[int, Scores], ids: list[str]) -> np.ndarray:
    """Average each question's score over seeds.

    Args:
        seeds: Output of ``load_cell``.
        ids: Question keys present in every seed.

    Returns:
        One mean score per question, in the order of ``ids``.
    """
    return np.array([[s[i] for i in ids] for _, s in sorted(seeds.items())]).mean(0)
