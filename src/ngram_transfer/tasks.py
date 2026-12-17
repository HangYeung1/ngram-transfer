"""Planned jobs and the frozen manifests that list them."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Evaluation:
    """The final evaluation of a training run.

    Attributes:
        sets: Evaluation sets.
        bypass: Also evaluate with the added memory bypassed.
        latency: Also measure generation latency.
    """

    sets: list[str]
    bypass: bool
    latency: bool


@dataclass(frozen=True)
class TrainingTask:
    """One training run of a group at one seed.

    Attributes:
        group: Group name from the spec.
        run: Run directory. It depends only on the run settings.
        model: Key of ``models`` in ``common.yaml``.
        arch: ``original``, ``engram``, or ``ffn``.
        strategy: ``full`` or ``lora``.
        rows: Engram table rows per head.
        lr: Learning rate of the pretrained weights.
        addition_lr: Learning rate of added dense parameters.
        table_lr: Learning rate of the Engram tables.
        seed: Training seed.
        evaluation: Final evaluation plan.
        temporary_checkpoints: Delete the selected checkpoint once the final
            evaluation is complete.
        config: Full run configuration with ``model`` and ``train`` sections,
            as ``scripts/train.py`` reads it.
    """

    group: str
    run: Path

    model: str
    arch: str
    strategy: str
    rows: int
    lr: float
    addition_lr: float
    table_lr: float
    seed: int

    evaluation: Evaluation
    temporary_checkpoints: bool
    config: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        """Return the task as a JSON-ready dict.

        Returns:
            Every field, with ``run`` as a string.
        """
        return {**asdict(self), "run": str(self.run)}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TrainingTask:
        """Build a task from its JSON form.

        Args:
            data: Output of ``to_json``.

        Returns:
            The task.
        """
        return cls(
            group=data["group"],
            run=Path(data["run"]),
            model=data["model"],
            arch=data["arch"],
            strategy=data["strategy"],
            rows=data["rows"],
            lr=data["lr"],
            addition_lr=data["addition_lr"],
            table_lr=data["table_lr"],
            seed=data["seed"],
            evaluation=Evaluation(**data["evaluation"]),
            temporary_checkpoints=data["temporary_checkpoints"],
            config=data["config"],
        )


@dataclass(frozen=True)
class BaseReference:
    """One evaluation of a pretrained model.

    Attributes:
        group: ``base/<k>shot``.
        model: Key of ``models`` in ``common.yaml``.
        name: Hugging Face model name.
        revision: Model revision.
        fewshot: Number of in-context examples.
        sets: Evaluation sets.
        latency: Also measure generation latency.
        batch_size: Evaluation batch size.
        output: Directory that holds the published evaluation in ``base/``.
    """

    group: str
    model: str
    name: str
    revision: str

    fewshot: int
    sets: list[str]
    latency: bool
    batch_size: int
    output: Path

    def to_json(self) -> dict[str, Any]:
        """Return the reference as a JSON-ready dict.

        Returns:
            Every field, with ``output`` as a string.
        """
        return {**asdict(self), "output": str(self.output)}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> BaseReference:
        """Build a reference from its JSON form.

        Args:
            data: Output of ``to_json``.

        Returns:
            The reference.
        """
        return cls(
            group=data["group"],
            model=data["model"],
            name=data["name"],
            revision=data["revision"],
            fewshot=data["fewshot"],
            sets=data["sets"],
            latency=data["latency"],
            batch_size=data["batch_size"],
            output=Path(data["output"]),
        )


Task = TrainingTask | BaseReference


def task_from_json(data: dict[str, Any]) -> Task:
    """Build either kind of job from its JSON form.

    Args:
        data: Output of ``TrainingTask.to_json`` or ``BaseReference.to_json``.
            Only a base reference has ``fewshot``.

    Returns:
        The job.
    """
    return BaseReference.from_json(data) if "fewshot" in data else TrainingTask.from_json(data)


def _optional_path(value: str | None) -> Path | None:
    """Convert an optional JSON path.

    Args:
        value: Path string, or None.

    Returns:
        The path, or None.
    """
    return Path(value) if value else None


@dataclass(frozen=True)
class SweepPlan:
    """The frozen sweep: one first-seed run per swept combination.

    Attributes:
        jobs: Sweep runs. Each names its sweep group.
        reuse_root: Root of reusable runs, or None. Later stages use this one.
    """

    jobs: list[TrainingTask]
    reuse_root: Path | None

    def to_json(self) -> dict[str, Any]:
        """Return the plan as a JSON-ready dict.

        Returns:
            ``jobs`` and ``reuse_root``.
        """
        reuse_root = str(self.reuse_root) if self.reuse_root else None
        return {"jobs": [job.to_json() for job in self.jobs], "reuse_root": reuse_root}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SweepPlan:
        """Build a plan from its JSON form.

        Args:
            data: Output of ``to_json``.

        Returns:
            The plan.
        """
        return cls([TrainingTask.from_json(job) for job in data["jobs"]], _optional_path(data["reuse_root"]))


@dataclass(frozen=True)
class FinalPlan:
    """The frozen final plan: every condition at every seed, plus base references.

    Attributes:
        groups: Group to its run directories, one per seed in seed order.
        jobs: Each run once (groups with identical settings share runs), then
            the base references.
        winners: Sweep group to its winning run.
        reuse_root: Root of reusable runs, or None, carried over from the sweep.
    """

    groups: dict[str, list[Path]]
    jobs: list[Task]
    winners: dict[str, TrainingTask]
    reuse_root: Path | None

    def to_json(self) -> dict[str, Any]:
        """Return the plan as a JSON-ready dict.

        Returns:
            ``groups``, ``jobs``, ``winners``, and ``reuse_root``.
        """
        return {
            "groups": {group: [str(run) for run in runs] for group, runs in self.groups.items()},
            "jobs": [job.to_json() for job in self.jobs],
            "winners": {group: task.to_json() for group, task in self.winners.items()},
            "reuse_root": str(self.reuse_root) if self.reuse_root else None,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> FinalPlan:
        """Build a plan from its JSON form.

        Args:
            data: Output of ``to_json``.

        Returns:
            The plan.
        """
        return cls(
            groups={group: [Path(run) for run in runs] for group, runs in data["groups"].items()},
            jobs=[task_from_json(job) for job in data["jobs"]],
            winners={group: TrainingTask.from_json(task) for group, task in data["winners"].items()},
            reuse_root=_optional_path(data["reuse_root"]),
        )
