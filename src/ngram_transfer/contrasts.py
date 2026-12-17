"""Paired contrasts between experiment groups, with a question bootstrap."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

import numpy as np

from ngram_transfer.experiment import Experiment
from ngram_transfer.observability import read_json, write_json
from ngram_transfer.overlap import table_diagnostics
from ngram_transfer.results import Scores, resolve_run, run_scores
from ngram_transfer.tasks import BaseReference, FinalPlan

SeedScores = list[Scores]  # one entry per seed, in seed order
Term = tuple[int, str]  # (weight, group). A group ending in "/bypass" reads the bypassed evaluation
Contrast = Callable[..., dict]


def question_interval(per_item: np.ndarray, n_boot: int, seed: int = 0) -> list[float]:
    """Bootstrap the mean of a per-question effect by resampling questions.

    Calls with the same seed and question count draw the same resamples, so
    intervals of different contrasts on one question set stay paired.

    Args:
        per_item: One effect per question.
        n_boot: Bootstrap resamples, drawn in chunks of 100 to bound memory.
        seed: Generator seed.

    Returns:
        The 2.5th and 97.5th percentiles of the resampled means.

    Raises:
        ValueError: If ``n_boot`` is not positive or ``per_item`` is empty.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not len(per_item):
        raise ValueError("Bootstrap requires at least one question")

    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, n_boot, 100):
        indices = rng.integers(len(per_item), size=(min(100, n_boot - start), len(per_item)))
        boot.extend(per_item[indices].mean(axis=1))
    return np.percentile(boot, [2.5, 97.5]).tolist()


def paired(
    terms: Sequence[tuple[int, SeedScores]], seeds: Sequence[int], n_boot: int, subset: list[str] | None = None
) -> dict:
    """Average a weighted sum of groups over paired seeds, then bootstrap questions.

    Args:
        terms: ``(weight, scores)`` per group. Seeds pair by position.
        seeds: Seed labels, in the order of the scores.
        n_boot: Bootstrap resamples.
        subset: Question IDs to keep, or None for all.

    Returns:
        ``{"n": 0}`` for an empty subset. Otherwise, the estimate, the 95%
        question-bootstrap interval, the per-seed effect, and ``n``.

    Raises:
        ValueError: If the runs do not share the same question IDs, a group's
            seed count differs from ``seeds``, ``subset`` names a question
            the runs lack, or ``n_boot`` is not positive.
    """
    sets = [set(s) for _, scores in terms for s in scores]
    if not sets or not sets[0] or any(s != sets[0] for s in sets):
        raise ValueError("Contrast requires matching item IDs in every run")
    if any(len(scores) != len(seeds) for _, scores in terms):
        raise ValueError(f"Contrast requires one run per seed {list(seeds)} in every group")

    ids = sorted(sets[0] if subset is None else set(subset))
    if not set(ids) <= sets[0]:
        raise ValueError("Contrast subset names questions missing from the runs")
    if not ids:
        return {"n": 0}

    effects = np.zeros((len(seeds), len(ids)))  # [seed, question]
    for weight, scores in terms:
        effects += weight * np.array([[score[i] for i in ids] for score in scores])
    per_item = effects.mean(axis=0)

    return {
        "estimate": float(per_item.mean()),
        "ci95_questions": question_interval(per_item, n_boot),
        "per_seed": dict(zip(seeds, effects.mean(axis=1).tolist(), strict=True)),
        "n": len(ids),
    }


def memory_vs_controls(
    contrast: Contrast, group: str, strategies: list[str], memory: str, controls: list[str], models: list[str]
) -> dict:
    """Compare the memory architecture with each control, per model, and across two models.

    Args:
        contrast: Contrast function.
        group: Group template over ``model``, ``arch``, and ``strategy``.
        strategies: Adaptation strategies.
        memory: Architecture with the memory module.
        controls: Control architectures; ``bypass`` is the memory model with
            its module bypassed.
        models: Model keys. With two, also reports the second minus the first.

    Returns:
        ``<strategy>/<control>/<model>`` and ``<strategy>/<control>/<b>_minus_<a>`` to contrasts.
    """
    out = {}
    for strategy in strategies:
        for control in controls:
            terms: dict[str, list[Term]] = {}

            for model in models:
                mem = group.format(model=model, arch=memory, strategy=strategy)
                if control == "bypass":
                    ctl = mem + "/bypass"
                else:
                    ctl = group.format(model=model, arch=control, strategy=strategy)

                terms[model] = [(1, mem), (-1, ctl)]
                out[f"{strategy}/{control}/{model}"] = contrast(*terms[model])

            if len(models) == 2:
                a, b = models
                out[f"{strategy}/{control}/{b}_minus_{a}"] = contrast(*terms[b], *((-w, g) for w, g in terms[a]))
    return out


def memory_rate_choice(contrast: Contrast, group: str, strategies: list[str]) -> dict:
    """Compare memory learning rates: a strategy's own winner, the default, and the other strategy's winner.

    Args:
        contrast: Contrast function.
        group: Group template over ``strategy`` and ``role``. Roles are ``own``,
            ``default``, ``other``, and ``original`` (the model without memory).
        strategies: Exactly two strategies. The gap is the second minus the first.

    Returns:
        Per strategy: own minus default and minus other, and each rate choice
        minus the original model and minus its bypass. Also the change in the
        gap between strategies when moving from default to own rates.

    Raises:
        ValueError: If ``strategies`` does not have exactly two entries.
    """
    if len(strategies) != 2:
        raise ValueError(f"memory_rate_choice requires exactly two strategies, got {strategies}")
    a, b = strategies

    out = {}
    for strategy in strategies:
        own, default, other, original = (
            group.format(strategy=strategy, role=r) for r in ("own", "default", "other", "original")
        )
        out[f"{strategy}/own_minus_default"] = contrast((1, own), (-1, default))
        out[f"{strategy}/own_minus_other"] = contrast((1, own), (-1, other))

        for role, g in (("own", own), ("default", default), ("other", other)):
            out[f"{strategy}/{role}_minus_original"] = contrast((1, g), (-1, original))
            out[f"{strategy}/{role}_on_minus_bypass"] = contrast((1, g), (-1, g + "/bypass"))

    out[f"change_in_{b}_minus_{a}_gap"] = contrast(
        (1, group.format(strategy=b, role="own")),
        (-1, group.format(strategy=b, role="default")),
        (-1, group.format(strategy=a, role="own")),
        (1, group.format(strategy=a, role="default")),
    )
    return out


def table_size(
    contrast: Contrast, group: str, strategies: list[str], rows: list[int], low_overlap: list[str] | None
) -> dict:
    """Compare Engram table sizes with their bypass and with the reference size.

    Args:
        contrast: Contrast function.
        group: Group template over ``strategy`` and ``rows``.
        strategies: Adaptation strategies.
        rows: Table rows per head. The first is the reference.
        low_overlap: Low-overlap question IDs for the current set, or None if
            not measured for it.

    Returns:
        ``<strategy>/<rows>/<all|low_overlap>`` to the on-minus-bypass and
        on-minus-reference contrasts.
    """
    out = {}
    for strategy in strategies:
        reference = group.format(strategy=strategy, rows=rows[0])
        for n in rows:
            g = group.format(strategy=strategy, rows=n)

            for subset_name, ids in (("all", None), ("low_overlap", low_overlap)):
                if subset_name == "low_overlap" and ids is None:
                    continue
                out[f"{strategy}/{n}/{subset_name}"] = {
                    "on_minus_bypass": contrast((1, g), (-1, g + "/bypass"), subset=ids),
                    "on_minus_default": contrast((1, g), (-1, reference), subset=ids),
                }
    return out


def check_seeds(groups: dict[str, list[Path]], seeds: Sequence[int]) -> None:
    """Check that every group has one finished run per seed, in seed order.

    Args:
        groups: Group to run paths.
        seeds: Expected seeds.

    Raises:
        ValueError: If a group's recorded seeds differ.
    """
    for group, paths in groups.items():
        if [read_json(resolve_run(p) / "config.json")["train"]["seed"] for p in paths] != list(seeds):
            raise ValueError(f"{group} requires results for seeds {list(seeds)}")


def collision_section(families: dict[str, dict], groups: dict[str, list[Path]]) -> tuple[dict, dict[str, list[str]]]:
    """Measure Engram table collisions when the experiment has a ``table_size`` family.

    Removes ``overlap`` from the family's parameters, because ``table_size``
    receives the low-overlap questions instead.

    Args:
        families: Family name to parameters. Modified in place.
        groups: Group to run paths.

    Returns:
        ``{"collisions": ...}``, empty without a ``table_size`` family, and set
        name to low-overlap question IDs.
    """
    if "table_size" not in families:
        return {}, {}

    params = families["table_size"]
    overlap = params.pop("overlap")
    canonical = (params["group"].format(strategy=overlap["strategy"], rows=overlap["rows"]), overlap["seed"])
    collisions, low_overlap = table_diagnostics(groups, canonical, overlap["sets"])
    return {"collisions": collisions}, low_overlap


def base_reference_section(manifest: FinalPlan) -> dict:
    """Collect the published metrics of the base-model references.

    Args:
        manifest: The frozen final plan.

    Returns:
        ``{"base_references": ...}`` with ``<k>shot`` to metrics for each
        reference, or an empty dict if there are none.
    """
    refs = [job for job in manifest.jobs if isinstance(job, BaseReference)]
    if not refs:
        return {}
    return {"base_references": {f"{job.fewshot}shot": read_json(job.output / "base" / "metrics.json") for job in refs}}


def analyze(exp: Experiment, root: Path, manifest: FinalPlan, n_boot: int) -> Path:
    """Compute every contrast family of an experiment and write its analysis.

    Args:
        exp: Experiment.
        root: Run root.
        manifest: The frozen final plan.
        n_boot: Bootstrap resamples per contrast.

    Returns:
        Path of the written ``analysis.json``.

    Raises:
        ValueError: If ``n_boot`` is not positive, a family is unknown, or a group lacks a seed.
    """
    if n_boot < 1:
        raise ValueError("--n-boot must be positive")
    groups = manifest.groups
    check_seeds(groups, exp.seeds)
    families = {name: dict(params) for name, params in exp.spec.get("analysis", {}).items()}
    if unknown := set(families) - set(FAMILIES):
        raise ValueError(f"{exp.name}: unknown analysis families {sorted(unknown)}")

    @cache
    def scores(group: str, name: str, metric: str) -> SeedScores:
        """Load a group's scores. A ``/bypass`` suffix selects the bypassed evaluation.

        Args:
            group: Group, optionally ending in ``/bypass``.
            name: Evaluation set.
            metric: Per-question field.

        Returns:
            Question key to score, per seed.
        """
        set_name = name + ("_bypass" if group.endswith("/bypass") else "")
        return [run_scores(run, set_name, metric) for run in groups[group.removesuffix("/bypass")]]

    report: dict = {name: {} for name in families}
    collisions, low_overlap = collision_section(families, groups)
    report.update(collisions)
    report.update(base_reference_section(manifest))

    def contrast_for(name: str, metric: str) -> Contrast:
        """Bind a contrast function to one evaluation set and metric.

        Args:
            name: Evaluation set.
            metric: Per-question field.

        Returns:
            A function from ``(weight, group)`` terms and an optional question
            subset to the ``paired`` result.
        """

        def contrast(*terms: Term, subset: list[str] | None = None) -> dict:
            """Compute a paired contrast of groups.

            Args:
                *terms: ``(weight, group)`` per group.
                subset: Question IDs to keep, or None for all.

            Returns:
                The ``paired`` result.
            """
            return paired([(w, scores(g, name, metric)) for w, g in terms], exp.seeds, n_boot, subset)

        return contrast

    for name, metrics in exp.eval_sets.items():
        for metric in metrics:
            contrast = contrast_for(name, metric)
            key = f"{name}/{metric}"

            for family, params in families.items():
                if family == "table_size":
                    report[family][key] = table_size(contrast, **params, low_overlap=low_overlap.get(name))
                else:
                    report[family][key] = FAMILIES[family](contrast, **params)

    path = exp.manifest_dir(root) / "analysis.json"
    write_json(path, report)
    return path


FAMILIES: dict[str, Callable[..., dict]] = {
    "memory_vs_controls": memory_vs_controls,
    "memory_rate_choice": memory_rate_choice,
    "table_size": table_size,
}
