#!/usr/bin/env python3
"""Build reproducible QA splits and evaluation subsets."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi

from ngram_transfer.data import SPLIT_DIR, split_path, write_jsonl
from ngram_transfer.observability import atomic_path
from ngram_transfer.splits import OverlapRule, fit_vectorizer, seeded_order, select_disjoint

PAIR_FIELDS = [
    "partition",
    "similarity",
    "shared_answer",
    "excluded",
    "candidate_id",
    "candidate",
    "reference_id",
    "reference",
]

PINNED_REVISIONS = {
    "triviaqa": "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
    "nq": "5dd9790a83002ad084ddeb7c420dc716852c6f28",
    "hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
}
HELLASWAG_ROWS = 10_042

DATASETS = {
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext"),
    "nq": ("google-research-datasets/nq_open", "nq_open"),
    "hellaswag": ("Rowan/hellaswag", None),
}


@dataclass
class Splits:
    """Every sampled split, with what was excluded and which pairs were flagged.

    Attributes:
        files: Split name to rows, in write order.
        exclusions: Excluded candidates with their partition and reason.
        pairs: Flagged similar pairs, most similar first.
    """

    files: dict[str, list[dict]]
    exclusions: list[dict]
    pairs: list[dict]


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed options.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--out", default=str(SPLIT_DIR))
    ap.add_argument("--seed", type=int, default=595)

    ap.add_argument(
        "--latest-revisions",
        action="store_true",
        help="resolve current dataset revisions instead of the pinned commits",
    )

    ap.add_argument(
        "--restore-hellaswag",
        action="store_true",
        help="only restore the git-ignored HellaSwag split from the pinned revision",
    )

    sizes = ap.add_argument_group("split sizes")
    sizes.add_argument("--n-train", type=int, default=10_000)
    sizes.add_argument("--n-dev", type=int, default=1_000)
    sizes.add_argument("--n-test", type=int, default=2_000)
    sizes.add_argument("--n-nq", type=int, default=1_000)
    sizes.add_argument("--n-recall", type=int, default=1_000)
    return ap.parse_args()


def dataset_revision(repo: str) -> str:
    """Resolve the current commit of a Hugging Face dataset repository.

    Args:
        repo: Dataset repository ID.

    Returns:
        The commit SHA.

    Raises:
        RuntimeError: If the Hub does not report a revision.
    """
    sha = HfApi().dataset_info(repo).sha
    if sha is None:
        raise RuntimeError(f"no revision reported for dataset {repo}")
    return sha


def _load(name: str, split: str, revision: str | None) -> Dataset:
    """Load one split of a dataset named in ``DATASETS``.

    Args:
        name: Key in ``DATASETS``.
        split: Dataset split name.
        revision: Dataset commit, or None for the latest.

    Returns:
        The loaded split.
    """
    repo, cfg = DATASETS[name]
    return load_dataset(repo, cfg, split=split, revision=revision)


def _as_obj(x: Any) -> Any:
    """Parse a field that some dataset revisions store as a Python literal string.

    Args:
        x: Field value.

    Returns:
        The parsed literal if ``x`` is a string, else ``x`` unchanged.
    """
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_triviaqa(split: str, revision: str | None) -> list[dict]:
    """Load TriviaQA ``rc.nocontext`` questions, one row per unique question ID.

    Args:
        split: ``"train"`` or ``"validation"``.
        revision: Dataset commit, or None for the latest.

    Returns:
        Rows with ``id``, ``question``, ``answer`` (canonical value), and
        ``aliases`` (value first, then the dataset aliases), sorted by ID.
    """
    ds = _load("triviaqa", split, revision).remove_columns(["entity_pages", "search_results"])
    seen, rows = set(), []
    for r in ds:
        if r["question_id"] in seen:
            continue
        seen.add(r["question_id"])

        ans = _as_obj(r["answer"])
        aliases = list(dict.fromkeys([ans["value"], *ans["aliases"]]))
        rows.append({"id": r["question_id"], "question": r["question"], "answer": ans["value"], "aliases": aliases})
    return sorted(rows, key=lambda r: r["id"])


def load_nq(revision: str | None) -> list[dict]:
    """Load NQ-open validation questions with every reference answer.

    Args:
        revision: Dataset commit, or None for the latest.

    Returns:
        Rows with ``id`` (``nq_val_<index>``), ``question``, ``answer`` (the
        first reference), and ``aliases`` (all references), in dataset order.
    """
    ds = _load("nq", "validation", revision)
    rows = []
    for i, r in enumerate(ds):
        answers = list(_as_obj(r["answer"]))
        rows.append({"id": f"nq_val_{i}", "question": r["question"], "answer": answers[0], "aliases": answers})
    return rows


def _hs_preprocess(text: str) -> str:
    """Clean HellaSwag text the way lm-evaluation-harness does.

    Args:
        text: Raw context or ending.

    Returns:
        Text with ``[title]`` markers turned into sentence breaks and other
        bracketed tags removed.
    """
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load_hellaswag(revision: str | None) -> list[dict]:
    """Load HellaSwag validation with lm-evaluation-harness preprocessing.

    Args:
        revision: Dataset commit, or None for the latest.

    Returns:
        Rows with ``id``, ``query`` (activity label and context), four
        ``choices``, and the integer ``label``, in dataset order.
    """
    ds = _load("hellaswag", "validation", revision)
    rows = []

    for r in ds:
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()

        rows.append(
            {
                "id": f"hs_val_{r['ind']}",
                "query": _hs_preprocess(r["activity_label"] + ": " + ctx),
                "choices": [_hs_preprocess(e) for e in _as_obj(r["endings"])],
                "label": int(r["label"]),
            }
        )

    return rows


def resolve_revisions(latest: bool) -> dict[str, str]:
    """Choose the dataset revisions to build from.

    Args:
        latest: Resolve the current Hub revisions instead of the pinned commits.

    Returns:
        Dataset name to commit SHA.
    """
    if latest:
        return {name: dataset_revision(repo) for name, (repo, _) in DATASETS.items()}
    return dict(PINNED_REVISIONS)


def build_splits(args: argparse.Namespace, revisions: dict[str, str], rule: OverlapRule) -> Splits:
    """Sample every split in dependency order (see the module docstring).

    Args:
        args: Parsed options (seed and sizes).
        revisions: Dataset commits.
        rule: Overlap thresholds.

    Returns:
        The splits, exclusions, and flagged pairs.
    """
    tqa_train = load_triviaqa("train", revisions["triviaqa"])
    tqa_val = load_triviaqa("validation", revisions["triviaqa"])
    nq = load_nq(revisions["nq"])
    print(f"TriviaQA train={len(tqa_train)} validation={len(tqa_val)}; NQ validation={len(nq)}")
    vec = fit_vectorizer([r["question"] for r in tqa_train + tqa_val + nq])

    # Test has no references, so only duplicates within the partition are removed.
    seed = args.seed
    test, ex_test, _ = select_disjoint(tqa_val, args.n_test, [], vec, rule, seed=seed)

    dev, ex_dev, log_dev = select_disjoint(tqa_train, args.n_dev, test, vec, rule, seed=seed + 1)
    train, ex_train, log_train = select_disjoint(
        tqa_train, args.n_train, test + dev, vec, rule, seed=seed + 2, exclude_ids={r["id"] for r in dev}
    )

    nq_eval, ex_nq, log_nq = select_disjoint(nq, args.n_nq, train, vec, rule, seed=seed + 3)
    recall = [train[i] for i in seeded_order(len(train), seed + 4)[: args.n_recall]]

    hs = load_hellaswag(revisions["hellaswag"])

    exclusions = (
        [dict(e, partition="test") for e in ex_test]
        + [dict(e, partition="dev") for e in ex_dev]
        + [dict(e, partition="train") for e in ex_train]
        + [dict(e, partition="nq") for e in ex_nq]
    )

    logs = [("dev_vs_test", log_dev), ("train_vs_test_dev", log_train), ("nq_vs_train", log_nq)]
    pairs = sorted(
        (dict(p, partition=part) for part, log in logs for p in log), key=lambda p: p["similarity"], reverse=True
    )

    trivia = {"triviaqa_train": train, "triviaqa_dev": dev, "triviaqa_test": test, "triviaqa_train_recall": recall}
    files = {**trivia, "nq": nq_eval, "hellaswag": hs}
    return Splits(files, exclusions, pairs)


def write_manifest(
    path: Path, args: argparse.Namespace, revisions: dict[str, str], rule: OverlapRule, splits: Splits
) -> dict:
    """Record revisions, settings, and counts for the built splits.

    Args:
        path: Manifest file to write.
        args: Parsed options (seed).
        revisions: Dataset commits used.
        rule: Overlap thresholds used.
        splits: The built splits.

    Returns:
        The written manifest.
    """
    files = splits.files

    counts = {
        "train": len(files["triviaqa_train"]),
        "dev": len(files["triviaqa_dev"]),
        "test": len(files["triviaqa_test"]),
        "train_recall": len(files["triviaqa_train_recall"]),
        "nq": len(files["nq"]),
        "hellaswag": len(files["hellaswag"]),
    }

    excluded = {p: sum(e["partition"] == p for e in splits.exclusions) for p in ["test", "dev", "train", "nq"]}

    manifest = {
        "datasets": {
            name: {"repo": repo, "config": cfg, "revision": revisions[name]} for name, (repo, cfg) in DATASETS.items()
        },
        "seed": args.seed,
        "overlap_rule": asdict(rule),
        "similarity": "TF-IDF cosine, char_wb 3-5 grams over normalized questions",
        "counts": counts,
        "excluded": excluded,
        "flagged_pairs": len(splits.pairs),
    }

    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def restore_hellaswag(out: Path) -> None:
    """Restore ``hellaswag_val.jsonl`` from the pinned HellaSwag revision.

    Args:
        out: Split directory that receives the file.

    Raises:
        SystemExit: If the existing or downloaded split has the wrong row count.
    """
    target = split_path("hellaswag", out)
    if target.exists():
        with target.open() as stream:
            if sum(1 for _ in stream) == HELLASWAG_ROWS:
                return
        raise SystemExit(f"{target} has an unexpected row count")

    rows = load_hellaswag(PINNED_REVISIONS["hellaswag"])
    if len(rows) != HELLASWAG_ROWS:
        raise SystemExit("Unexpected number of records in pinned HellaSwag validation set")
    with atomic_path(target) as staged:
        write_jsonl(staged, rows)


def main() -> None:
    """Build every split and write it with its exclusions, flagged pairs, and manifest."""
    args = parse_args()
    out = Path(args.out)
    if args.restore_hellaswag:
        restore_hellaswag(out)
        return

    rule = OverlapRule()
    revisions = resolve_revisions(args.latest_revisions)
    print("dataset revisions:", revisions)
    splits = build_splits(args, revisions, rule)

    for name, rows in splits.files.items():
        write_jsonl(split_path(name, out), rows)
    write_jsonl(out / "exclusions.jsonl", splits.exclusions)
    with open(out / "overlap_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(splits.pairs)

    manifest = write_manifest(out / "manifest.json", args, revisions, rule, splits)
    print(json.dumps(manifest["counts"]), json.dumps(manifest["excluded"]))


if __name__ == "__main__":
    main()
