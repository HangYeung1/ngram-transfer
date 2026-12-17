"""Turn an experiment spec into the jobs that run it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ngram_transfer.config import load_config, read_config
from ngram_transfer.data import split_path
from ngram_transfer.jobs import matching_config, reusable_run
from ngram_transfer.observability import read_json
from ngram_transfer.tasks import BaseReference, Evaluation, FinalPlan, SweepPlan, Task, TrainingTask

# Run settings an entry can give, and the order a run directory is named by.
SETTINGS = ("model", "arch", "strategy", "rows", "lr", "addition_lr", "table_lr")
ENTRY_KEYS = {"group", "set", "latency_seeds", "trajectory_seeds", *SETTINGS}
SPEC_KEYS = {"pilot", "sweeps", "conditions", "base_references", "analysis"}


@dataclass
class Experiment:
    """A loaded experiment spec with its shared settings.

    Attributes:
        name: Spec file stem. Manifests go to ``<root>/<name>/``.
        spec: The spec sections.
        common: Shared models, seeds, and evaluation sets.
        defaults: Table rows and memory rates from the base config.
        base: Base training config applied to every run.
    """

    name: str
    spec: dict
    common: dict
    defaults: dict
    base: dict

    @property
    def seeds(self) -> list[int]:
        """Seeds of every final condition."""
        return self.common["seeds"]

    @property
    def eval_sets(self) -> dict[str, list[str]]:
        """Final evaluation sets and their per-question metrics."""
        return self.common["eval_sets"]

    def manifest_dir(self, root: Path) -> Path:
        """Return the directory of this experiment's manifests and analysis.

        Args:
            root: Run root.

        Returns:
            ``<root>/<name>``.
        """
        return root / self.name


def load_experiment(path: Path, base_config: Path) -> Experiment:
    """Load a spec, the common file beside it, and a base config.

    Args:
        path: Spec file. ``common.yaml`` is read from the same directory.
        base_config: Base training config.

    Returns:
        The experiment.
    """
    spec = read_config(path)
    common = read_config(path.parent / "common.yaml")
    return experiment_from(path.stem, spec, common, read_config(base_config))


def experiment_from(name: str, spec: dict, common: dict, base: dict) -> Experiment:
    """Check a spec and attach its shared settings and base config.

    Args:
        name: Experiment name. Manifests go to ``<root>/<name>/``.
        spec: Spec sections.
        common: Shared models, seeds, and evaluation sets.
        base: Base training config.

    Returns:
        The experiment.

    Raises:
        ValueError: If the spec has unknown sections, is missing conditions, or
            has an entry with unknown fields or no ``group``.
    """
    if unknown := set(spec) - SPEC_KEYS:
        raise ValueError(f"{name}: unknown sections {sorted(unknown)}")
    if "conditions" not in spec:
        raise ValueError(f"{name}: missing conditions")

    for section in ("pilot", "sweeps", "conditions"):
        for entry in spec.get(section, []):
            if unknown := set(entry) - ENTRY_KEYS:
                raise ValueError(f"{name}: unknown fields {sorted(unknown)} in {section}")
            if "group" not in entry:
                raise ValueError(f"{name}: an entry in {section} has no group")

    defaults = {
        "rows": base["model"]["engram"]["table_size_per_head"][0],
        "addition_lr": base["train"]["addition_lr"],
        "table_lr": base["train"]["table_lr"],
    }
    return Experiment(name, spec, common, defaults, base)


def resolve(exp: Experiment, field: str, value: Any, bound: dict, winners: dict[str, TrainingTask]) -> Any:
    """Resolve one entry value given the settings already bound.

    Args:
        exp: Experiment.
        field: Setting name.
        value: Value as written in the spec.
        bound: Settings bound by earlier fields.
        winners: Sweep group to winning task.

    Returns:
        A value, or a list of values to expand.

    Raises:
        ValueError: If the value refers to a setting not bound yet, or to an
            unknown sweep group.
    """
    if value == "selected":
        return exp.common["selected_lr"][bound["model"]][f"{bound['arch']}_{bound['strategy']}"]

    if isinstance(value, dict) and set(value) == {"sweep"}:
        group = value["sweep"].format(**bound)
        if group not in winners:
            raise ValueError(f"{exp.name}: no sweep winner for {group!r}; run select after the sweep")
        return getattr(winners[group], field)

    if isinstance(value, dict):
        if "strategy" not in bound:
            raise ValueError(f"{exp.name}: {field} depends on strategy; list strategy first")
        return resolve(exp, field, value[bound["strategy"]], bound, winners)
    return value


def expand(exp: Experiment, entry: dict, winners: dict[str, TrainingTask]) -> list[tuple[str, dict]]:
    """Expand an entry into its groups.

    Args:
        exp: Experiment.
        entry: Spec entry.
        winners: Sweep group to winning task.

    Returns:
        ``(group name, settings)`` per combination, in the order the fields are written.

    Raises:
        ValueError: If a setting is a string where a number is needed.
    """
    combos: list[dict] = [{}]
    for field, value in entry.items():
        if field not in SETTINGS:
            continue
        combos = [
            {**bound, field: item} for bound in combos for item in _as_list(resolve(exp, field, value, bound, winners))
        ]

    settings = [{**exp.defaults, **c} for c in combos]
    for s in settings:
        for field in ("lr", "addition_lr", "table_lr"):
            if not isinstance(s[field], float):
                raise ValueError(f"{exp.name}: {field}={s[field]!r} must be a float such as 5.0e-6")
    return [(entry["group"].format(**s), s) for s in settings]


def _as_list(value: Any) -> list:
    """Wrap a single value in a list.

    Args:
        value: A value or a list of values.

    Returns:
        ``value`` itself if it is a list, else ``[value]``.
    """
    return value if isinstance(value, list) else [value]


def run_directory(parent: Path, settings: dict, seed: int, defaults: dict) -> Path:
    """Return a run directory named by its settings.

    Table rows and memory rates get a directory level only when they differ
    from the base config.

    Args:
        parent: Directory for this kind of run.
        settings: Run settings.
        seed: Training seed.
        defaults: Default rows and memory rates.

    Returns:
        ``<parent>/<model>/[rows<n>/][dense<a>_table<t>/]<arch>_<strategy>/lr<lr>_seed<seed>``.
    """
    path = parent / settings["model"]
    if settings["rows"] != defaults["rows"]:
        path /= f"rows{settings['rows']}"
    if (settings["addition_lr"], settings["table_lr"]) != (defaults["addition_lr"], defaults["table_lr"]):
        path /= f"dense{settings['addition_lr']:g}_table{settings['table_lr']:g}"
    return path / f"{settings['arch']}_{settings['strategy']}" / f"lr{settings['lr']:g}_seed{seed}"


def overrides(exp: Experiment, settings: dict, seed: int, save: str, trajectory: bool, extra: dict) -> dict:
    """Return the ``--set`` overrides of the base config for one run.

    Args:
        exp: Experiment.
        settings: Run settings.
        seed: Training seed.
        save: Checkpoint policy (``best`` or ``none``).
        trajectory: Whether to record the live HellaSwag trajectory.
        extra: The entry's own ``set`` overrides, applied last.

    Returns:
        Dotted config key to value.
    """
    model = exp.common["models"][settings["model"]]

    values = {
        "model.name": model["name"],
        "model.revision": model["revision"],
        "model.engram.table_size_per_head": [settings["rows"], settings["rows"]],
        "train.lr": settings["lr"],
        "train.seed": seed,
        "train.addition_lr": settings["addition_lr"],
        "train.table_lr": settings["table_lr"],
        "train.save": save,
        **model.get("set", {}),
    }

    if trajectory:
        values["train.trajectory_path"] = str(split_path("hellaswag"))
    return {**values, **extra}


def trial(exp: Experiment, root: Path, group: str, settings: dict, seed: int, stage: str, entry: dict) -> TrainingTask:
    """Describe one training run.

    Args:
        exp: Experiment.
        root: Run root.
        group: Group name.
        settings: Run settings.
        seed: Training seed.
        stage: ``pilot``, ``sweep``, or ``final``. Sweep runs keep no weights;
            final seeds outside ``keep_checkpoint_seeds`` keep theirs only until
            final evaluation succeeds.
        entry: The spec entry, for its ``set``, ``latency_seeds``, and ``trajectory_seeds``.

    Returns:
        The task.
    """
    final = stage == "final"
    parent = {"pilot": root / "pilot", "sweep": root / "sweep_runs", "final": root}[stage]
    run = run_directory(parent, settings, seed, exp.defaults)

    trajectory = final and seed in entry.get("trajectory_seeds", [])
    values = overrides(exp, settings, seed, "none" if stage == "sweep" else "best", trajectory, entry.get("set", {}))

    _, train_cfg, raw = load_config(
        exp.base,
        arch=settings["arch"],
        strategy=settings["strategy"],
        overrides=[f"{key}={json.dumps(value)}" for key, value in values.items()],
    )

    train_cfg.output_dir = str(run)
    train_config = asdict(train_cfg)
    if train_cfg.trajectory_path is None:
        train_config.pop("trajectory_path")

    evaluation = Evaluation(
        sets=list(exp.eval_sets),
        bypass=settings["arch"] != "original",
        latency=final and seed in entry.get("latency_seeds", []),
    )

    return TrainingTask(
        group=group,
        run=run,
        model=settings["model"],
        arch=settings["arch"],
        strategy=settings["strategy"],
        rows=settings["rows"],
        lr=settings["lr"],
        addition_lr=settings["addition_lr"],
        table_lr=settings["table_lr"],
        seed=seed,
        evaluation=evaluation,
        temporary_checkpoints=final and seed not in exp.common["keep_checkpoint_seeds"],
        config={"model": raw["model"], "train": train_config},
    )


def pilot_plan(exp: Experiment, root: Path) -> list[TrainingTask]:
    """Plan the pilot: one first-seed run per group.

    Args:
        exp: Experiment.
        root: Run root.

    Returns:
        The pilot tasks.
    """
    return [
        trial(exp, root, group, s, exp.seeds[0], "pilot", entry)
        for entry in exp.spec.get("pilot", [])
        for group, s in expand(exp, entry, {})
    ]


def sweep_plan(exp: Experiment, root: Path, reuse_root: Path | None) -> SweepPlan:
    """Plan the sweep: one first-seed run per combination.

    Args:
        exp: Experiment.
        root: Run root.
        reuse_root: Root of reusable runs, or None. Later stages use the one recorded here.

    Returns:
        The sweep plan.
    """
    tasks = [
        trial(exp, root, group, s, exp.seeds[0], "sweep", entry)
        for entry in exp.spec.get("sweeps", [])
        for group, s in expand(exp, entry, {})
    ]
    return SweepPlan(tasks, reuse_root)


def select_winners(sweep: SweepPlan) -> dict[str, TrainingTask]:
    """Pick each sweep group's best run.

    The ranking is dev EM, then F1, then earlier exposure, then smaller rates.
    Ranking raises ``RuntimeError`` if a run has no result with a matching config.

    Args:
        sweep: The frozen sweep plan.

    Returns:
        Sweep group to winning task.
    """

    def rank(task: TrainingTask) -> tuple:
        """Build the sort key of one sweep run. A larger key ranks higher.

        Args:
            task: Sweep task.

        Returns:
            Dev EM, dev F1, and the negated exposure and rates.

        Raises:
            RuntimeError: If the run has no result with a matching config.
        """
        # A reusable run already has a matching result.
        run = reusable_run(task, sweep.reuse_root) or task.run
        if run == task.run and not ((run / "result.json").is_file() and matching_config(run, task)):
            raise RuntimeError(f"Missing matching sweep result: {run}")

        best = read_json(run / "result.json")["best"]
        return best["em"], best["f1"], -best["exposure"], -task.lr, -task.addition_lr, -task.table_lr

    groups: dict[str, list[TrainingTask]] = {}
    for task in sweep.jobs:
        groups.setdefault(task.group, []).append(task)
    return {group: max(tasks, key=rank) for group, tasks in groups.items()}


def base_reference(exp: Experiment, root: Path, ref: dict) -> BaseReference:
    """Describe one base-model evaluation.

    Args:
        exp: Experiment.
        root: Run root.
        ref: Spec entry with ``model``, ``fewshot``, ``batch_size``, and optionally
            ``output``. ``output`` is a directory under ``root``. It defaults to
            ``<model>/base`` or ``<model>/base_5shot``.

    Returns:
        The reference task.
    """
    model = exp.common["models"][ref["model"]]
    fewshot = ref["fewshot"]

    return BaseReference(
        group=f"base/{fewshot}shot",
        model=ref["model"],
        name=model["name"],
        revision=model["revision"],
        fewshot=fewshot,
        sets=exp.common["fewshot_sets"] if fewshot else list(exp.eval_sets),
        latency=not fewshot,
        batch_size=ref["batch_size"],
        output=root / ref.get("output", f"{ref['model']}/{'base_5shot' if fewshot else 'base'}"),
    )


def final_plan(exp: Experiment, root: Path, sweep: SweepPlan) -> FinalPlan:
    """Plan every condition at every seed, plus base-model references.

    Args:
        exp: Experiment.
        root: Run root.
        sweep: The frozen sweep plan. Its reuse root carries over.

    Returns:
        The final plan.

    Raises:
        ValueError: If two entries define the same group.
    """
    winners = select_winners(sweep)

    groups: dict[str, list[TrainingTask]] = {}
    for entry in exp.spec["conditions"]:
        for group, settings in expand(exp, entry, winners):
            if group in groups:
                raise ValueError(f"{exp.name}: group {group!r} is defined twice")
            groups[group] = [trial(exp, root, group, settings, seed, "final", entry) for seed in exp.seeds]

    runs = {t.run: t for tasks in groups.values() for t in tasks}
    refs = [base_reference(exp, root, ref) for ref in exp.spec.get("base_references", [])]
    jobs: list[Task] = [*runs.values(), *refs]

    return FinalPlan(
        groups={g: [t.run for t in tasks] for g, tasks in groups.items()},
        jobs=jobs,
        winners=winners,
        reuse_root=sweep.reuse_root,
    )
