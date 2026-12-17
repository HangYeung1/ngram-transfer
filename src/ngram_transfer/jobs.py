"""Run one planned job: train, evaluate, and skip work that is already done."""

from __future__ import annotations

import fcntl
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, TextIO

from ngram_transfer.checkpoint import checkpoint_path, remove_after_upload
from ngram_transfer.observability import RunTrace, read_json, run_lock, write_json
from ngram_transfer.tasks import BaseReference, Task, TrainingTask

logger = logging.getLogger(__name__)


def matching_config(run: Path, task: TrainingTask, *, reused: bool = False) -> bool:
    """Check whether ``run/config.json`` records the task's configuration.

    A reused run may differ only in settings that do not change the trained
    weights: batch sizes for memory, logging, the save policy, and how the
    HellaSwag trajectory was recorded (live, or from saved checkpoints).

    Args:
        run: Run directory.
        task: Training task.
        reused: Whether the run comes from another root.

    Returns:
        True if the configurations match. False if no configuration is recorded.
    """
    if not (run / "config.json").is_file():
        return False
    cfg = read_json(run / "config.json")
    expected = task.config
    if cfg["model"] != expected["model"]:
        return False

    ignored = {"output_dir"}
    if reused:
        ignored.update(("save", "micro_batch_size", "eval_batch_size", "log_every", "trajectory_path"))
    return all(cfg["train"].get(k) == v for k, v in expected["train"].items() if k not in ignored)


def config_conflict(run: Path, task: TrainingTask) -> bool:
    """Check whether ``run`` records a configuration other than the task's.

    Args:
        run: Run directory.
        task: Training task.

    Returns:
        True if ``run/config.json`` exists and does not match.
    """
    return (run / "config.json").is_file() and not matching_config(run, task)


def evaluation_ready(
    directory: Path, sets: list[str] | tuple[str, ...], *, bypass: bool = False, latency: bool = False
) -> bool:
    """Check whether ``directory`` holds a complete published evaluation for ``sets``.

    Args:
        directory: Evaluation directory with ``metrics.json``.
        sets: Required evaluation sets.
        bypass: Also require the memory-bypassed sets.
        latency: Also require latency metrics.

    Returns:
        True if every metric and prediction file is present.
    """
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        return False
    try:
        metrics = read_json(metrics_path)
    except json.JSONDecodeError:
        return False

    keys = list(sets)
    if bypass:
        keys += [f"{name}_bypass" for name in sets]
    files_ready = all(name in metrics and (directory / f"{name}.jsonl").is_file() for name in keys)
    return files_ready and (not latency or "latency" in metrics)


def reusable_run(task: TrainingTask, reuse_root: Path | None) -> Path | None:
    """Find a finished run for ``task`` in another root laid out as ``<arch>_<strategy>/<run name>``.

    The recorded configuration must match and the run must have a result. Its
    weights are not needed: a sweep uses only the dev result, and a final job
    reuses a run only if its evaluation is published (``reused_evaluation_ready``).

    Args:
        task: Training task.
        reuse_root: Root to search, or None.

    Returns:
        The reusable run directory, or None.
    """
    if reuse_root is None:
        return None
    run = reuse_root / task.run.parent.name / task.run.name
    if run == task.run or not (run / "result.json").is_file():
        return None
    return run if matching_config(run, task, reused=True) else None


def trajectory_evaluations(task: TrainingTask) -> list[Path]:
    """List the HellaSwag trajectory evaluation directories a task must produce.

    Args:
        task: Training task.

    Returns:
        One directory per evaluated exposure, or an empty list without a trajectory.
    """
    train_cfg = task.config["train"]
    if not train_cfg.get("trajectory_path"):
        return []
    exposures = range(train_cfg["eval_every"], train_cfg["exposure"], train_cfg["eval_every"])
    directory = task.run / "eval"
    return [directory / f"exposure_{n}" for n in (*exposures, train_cfg["exposure"])]


def final_evaluation_ready(task: TrainingTask) -> bool:
    """Check whether a final task's training, evaluation, and trajectory are complete.

    Args:
        task: Training task.

    Returns:
        True if nothing is left to run.
    """
    run = task.run
    result = run / "result.json"
    if not result.is_file() or not matching_config(run, task):
        return False

    best = checkpoint_path(run, read_json(result))
    plan = task.evaluation
    final_ready = evaluation_ready(run / "eval" / best.stem, plan.sets, bypass=plan.bypass, latency=plan.latency)
    return final_ready and all(evaluation_ready(d, ("hellaswag",)) for d in trajectory_evaluations(task))


def release_temporary_checkpoints(task: TrainingTask, trace: RunTrace) -> None:
    """Delete a temporary selected checkpoint that this task created.

    Args:
        task: Training task.
        trace: Trace that records the release.
    """
    run = task.run
    owner = run / "temporary_checkpoints.json"
    if not task.temporary_checkpoints or not owner.is_file() or read_json(owner) != {"run": str(run)}:
        return

    if remove_after_upload(run):
        return

    best = checkpoint_path(run, read_json(run / "result.json"))
    if best.is_file():
        size = best.stat().st_size
        best.unlink()
        trace.event("temporary_checkpoint_released", path=str(best), size_bytes=size)


def tee(command: list[str], log: TextIO) -> int:
    """Run a command, copying its combined output to ``log`` and the logger as it arrives.

    Args:
        command: Program and arguments.
        log: Open text file for the output.

    Returns:
        The exit code.
    """
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"
    ) as process:
        assert process.stdout is not None

        for line in process.stdout:
            log.write(line)
            log.flush()
            logger.info(line.rstrip("\n"))
        return process.wait()


def run_script(script: str, *args: object, log_root: Path) -> None:
    """Run ``scripts/<script>.py`` in a subprocess and tee its output to a command trace.

    Args:
        script: Script name without ``.py``.
        *args: Command-line arguments, converted with ``str``.
        log_root: Directory for the command trace.

    Raises:
        subprocess.CalledProcessError: If the script exits with an error.
    """
    command = [sys.executable, "-u", f"scripts/{script}.py", *map(str, args)]
    logger.info("running %s", json.dumps(command))

    with RunTrace(log_root, f"{script}-command", command=command) as trace:
        with (trace.path / "console.log").open("w", encoding="utf-8") as log:
            returncode = tee(command, log)
            trace.event("process_exit", returncode=returncode)
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)


def freeze(path: Path, value: Any) -> None:
    """Write ``value`` once and refuse to replace a different existing value.

    Args:
        path: Destination file.
        value: JSON-serializable value.

    Raises:
        ValueError: If ``path`` already holds a different value.
    """
    if path.exists() and read_json(path) != value:
        raise ValueError(f"{path} already contains a different value. Use a new --root.")
    write_json(path, value)


def train(task: TrainingTask, device: str | None) -> None:
    """Train ``task`` unless a matching result (and any checkpoint it must keep) exists.

    Args:
        task: Training task.
        device: Torch device, or None for the default.

    Raises:
        ValueError: If the run directory holds a different configuration.
    """
    run = task.run
    if config_conflict(run, task):
        raise ValueError(f"Configuration differs from the manifest in {run}")

    save = task.config["train"]["save"]
    if (run / "result.json").is_file():
        if save == "none" or checkpoint_path(run, read_json(run / "result.json")).is_file():
            return

    if task.temporary_checkpoints and not any((run / "checkpoints").glob("exposure_*.pt")):
        write_json(run / "temporary_checkpoints.json", {"run": str(run)})

    config = run / "trial_config.json"
    freeze(config, task.config)

    args: list[object] = ["--config", config, "--output", run, "--upload-best", "--job-managed"]
    if device:
        args += ["--device", device]
    run_script("train", *args, log_root=run)


def evaluate_trial(task: TrainingTask, device: str | None) -> None:
    """Run the final evaluation of a trained task unless it is already complete.

    Args:
        task: Training task.
        device: Torch device, or None for the default.
    """
    run = task.run
    best = checkpoint_path(run, read_json(run / "result.json"))
    opts: list[object] = ["--run", run, "--batch-size", task.config["train"]["eval_batch_size"], "--job-managed"]
    if device:
        opts += ["--device", device]

    plan = task.evaluation
    if evaluation_ready(run / "eval" / best.stem, plan.sets, bypass=plan.bypass, latency=plan.latency):
        return

    run_script(
        "evaluate",
        *opts,
        *(["--bypass"] if plan.bypass else []),
        *(["--latency"] if plan.latency else []),
        log_root=run,
    )


def reused_evaluation_ready(task: TrainingTask, reused: Path) -> bool:
    """Check whether a reusable run has the task's final evaluation (latency aside).

    Args:
        task: Training task.
        reused: The reusable run.

    Returns:
        True if every required set is published for its selected checkpoint.
    """
    evaluation = reused / "eval" / checkpoint_path(reused, read_json(reused / "result.json")).stem
    return evaluation_ready(evaluation, task.evaluation.sets, bypass=task.evaluation.bypass)


def reuse_finished(task: TrainingTask, stage: str, reuse_root: Path | None, trace: RunTrace) -> bool:
    """Reuse results from another root, or local results, when they are complete.

    Args:
        task: Training task.
        stage: ``pilot``, ``sweep``, or ``final``.
        reuse_root: Root of reusable runs, or None.
        trace: Trace that records the reuse.

    Returns:
        True if nothing is left to run.
    """
    run = task.run
    reused = reusable_run(task, reuse_root)
    if reused and stage == "sweep":
        trace.event("reused_training", source=str(reused))
        return True

    if reused and reused_evaluation_ready(task, reused):
        write_json(run / "reused.json", {"run": str(reused)})
        trace.event("reused_evaluation", source=str(reused))
        return True

    if stage == "final" and final_evaluation_ready(task):
        trace.event("reused_local_evaluation", source=str(run))
        release_temporary_checkpoints(task, trace)
        return True
    return False


def run_trial(task: TrainingTask, stage: str, device: str | None, reuse_root: Path | None) -> None:
    """Run one training task under a per-run file lock, reusing finished work.

    Final tasks are also evaluated, and temporary checkpoints are released
    once evaluation is complete.

    Args:
        task: Training task.
        stage: ``pilot``, ``sweep``, or ``final``.
        device: Torch device, or None for the default.
        reuse_root: Root of reusable runs, or None.

    Raises:
        RuntimeError: If the final evaluation is incomplete after running.
    """
    run = task.run
    with run_lock(run), RunTrace(run, stage, task=task.to_json()) as trace:
        if reuse_finished(task, stage, reuse_root, trace):
            return

        train(task, device)
        if stage == "final":
            evaluate_trial(task, device)
            if not final_evaluation_ready(task):
                raise RuntimeError(f"Incomplete final evaluation for {run}")
            release_temporary_checkpoints(task, trace)


def eval_base(task: BaseReference, device: str | None) -> None:
    """Evaluate a base-model reference unless it is already complete.

    Args:
        task: Reference to evaluate.
        device: Torch device, or None for the default.
    """
    directory = task.output
    directory.mkdir(parents=True, exist_ok=True)

    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if evaluation_ready(directory / "base", task.sets, latency=task.latency):
            return

        opts: list[object] = ["--base", "--model-name", task.name, "--revision", task.revision]
        opts += ["--fewshot", task.fewshot, "--output", directory]
        opts += ["--sets", ",".join(task.sets), "--batch-size", task.batch_size]
        if device:
            opts += ["--device", device]
        run_script("evaluate", *opts, *(["--latency"] if task.latency else []), log_root=directory)


def job_state(task: Task, stage: str, reuse_root: Path | None) -> str:
    """Describe what running a job would do, without running it.

    Args:
        task: Job from a manifest.
        stage: ``pilot``, ``sweep``, or ``final``.
        reuse_root: Root of reusable runs, or None.

    Returns:
        ``done``, ``reuse <run>``, ``conflict`` (a different config is recorded), or ``pending``.
    """
    if isinstance(task, BaseReference):
        done = evaluation_ready(task.output / "base", task.sets, latency=task.latency)
        return "done" if done else "pending"

    run = task.run
    if config_conflict(run, task):
        return "conflict"
    if (run / "reused.json").is_file():
        return f"reuse {read_json(run / 'reused.json')['run']}"

    if stage == "final" and final_evaluation_ready(task):
        return "done"
    if stage != "final" and (run / "result.json").is_file():
        return "done"

    # Mirrors reuse_finished: a sweep reuses training. Other stages need its evaluation too.
    reused = reusable_run(task, reuse_root)
    if reused and (stage == "sweep" or reused_evaluation_ready(task, reused)):
        return f"reuse {reused}"
    return "pending"


def run_job(task: Task, stage: str, device: str | None, reuse_root: Path | None) -> None:
    """Run any planned job: a training task or a base-model reference.

    Args:
        task: Job from a manifest.
        stage: ``pilot``, ``sweep``, or ``final``.
        device: Torch device, or None for the default.
        reuse_root: Root of reusable runs, or None.
    """
    if isinstance(task, BaseReference):
        eval_base(task, device)
    else:
        run_trial(task, stage, device, reuse_root)
