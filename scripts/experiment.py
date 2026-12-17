#!/usr/bin/env python3
"""Plan, run, and analyze one experiment spec."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ngram_transfer.contrasts import analyze
from ngram_transfer.data import split_path
from ngram_transfer.experiment import (
    Experiment,
    final_plan,
    load_experiment,
    pilot_plan,
    sweep_plan,
)
from ngram_transfer.jobs import freeze, job_state, run_job
from ngram_transfer.observability import read_json
from ngram_transfer.tasks import BaseReference, FinalPlan, SweepPlan, Task

RUN_STAGES = ("pilot", "sweep", "final")


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse the command line.

    Returns:
        The parser (for errors) and the parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path, help="experiment spec")
    parser.add_argument("--config", type=Path, required=True, help="base training config")
    parser.add_argument("stage", choices=("plan", *RUN_STAGES, "select", "analyze", "status"))

    parser.add_argument("--root", type=Path, default=Path("runs"), help="run root shared by all experiments")
    parser.add_argument(
        "--reuse-root",
        type=Path,
        help="with plan or pilot: reuse matching runs laid out "
        "as <arch>_<strategy>/<run> under this root (plan records it for later stages)",
    )

    parser.add_argument("--task", type=int, help="zero-based job index for pilot, sweep, and final")
    parser.add_argument("--device", help="torch device; default is CUDA, then MPS, then CPU")
    parser.add_argument("--n-boot", type=int, default=10_000)
    return parser, parser.parse_args()


def stage_jobs(exp: Experiment, stage: str, root: Path, reuse_root: Path | None) -> tuple[Sequence[Task], Path | None]:
    """Load the job list of a runnable stage.

    Args:
        exp: Experiment.
        stage: ``pilot``, ``sweep``, or ``final``.
        root: Run root.
        reuse_root: ``--reuse-root``, used by the pilot. Later stages use the one in their manifest.

    Returns:
        The stage's jobs and the reuse root to use.

    Raises:
        SystemExit: If final jobs are requested before the HellaSwag split is restored.
    """
    manifests = exp.manifest_dir(root)
    if stage == "pilot":
        return pilot_plan(exp, root), reuse_root
    if stage == "sweep":
        sweep = SweepPlan.from_json(read_json(manifests / "sweep.json"))
        return sweep.jobs, sweep.reuse_root

    final = FinalPlan.from_json(read_json(manifests / "final.json"))
    if not split_path("hellaswag").is_file():
        raise SystemExit("Run scripts/splits.py --restore-hellaswag before final jobs")
    return final.jobs, final.reuse_root


def write_plan(path: Path, plan: SweepPlan | FinalPlan) -> None:
    """Freeze a plan and print its job count.

    Args:
        path: Manifest file.
        plan: Sweep or final plan.
    """
    freeze(path, plan.to_json())
    print(f"{len(plan.jobs)} jobs in {path}")


def print_status(exp: Experiment, root: Path) -> None:
    """Print the state of every job in the frozen sweep and final manifests.

    Args:
        exp: Experiment.
        root: Run root.
    """
    for stage in ("sweep", "final"):
        path = exp.manifest_dir(root) / f"{stage}.json"
        if not path.is_file():
            print(f"{stage}: not planned")
            continue

        manifest = SweepPlan.from_json(read_json(path)) if stage == "sweep" else FinalPlan.from_json(read_json(path))
        states = [job_state(task, stage, manifest.reuse_root) for task in manifest.jobs]
        for i, (task, state) in enumerate(zip(manifest.jobs, states, strict=True)):
            location = task.output if isinstance(task, BaseReference) else task.run
            print(f"{stage} {i:3d} {location}: {state}")

        counts = Counter(state.split()[0] for state in states)
        print(f"{stage}: " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())))


def run_stage(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Run the stage named in ``args``.

    Args:
        parser: Parser, for usage errors.
        args: Parsed options.
    """
    exp = load_experiment(args.spec, args.config)
    root = args.root.resolve()
    reuse_root = args.reuse_root.resolve() if args.reuse_root else None
    manifests = exp.manifest_dir(root)

    if args.stage in RUN_STAGES:
        jobs, reuse_root = stage_jobs(exp, args.stage, root, reuse_root)
        if args.task is None or not 0 <= args.task < len(jobs):
            parser.error(f"--task must be in 0..{len(jobs) - 1}")
        run_job(jobs[args.task], args.stage, args.device, reuse_root)
        return

    if args.stage == "plan":
        write_plan(manifests / "sweep.json", sweep_plan(exp, root, reuse_root))
    elif args.stage == "select":
        sweep = SweepPlan.from_json(read_json(manifests / "sweep.json"))

        write_plan(manifests / "final.json", final_plan(exp, root, sweep))
    elif args.stage == "analyze":
        print(analyze(exp, root, FinalPlan.from_json(read_json(manifests / "final.json")), args.n_boot))
    else:
        print_status(exp, root)


def main() -> None:
    """Run one stage of one experiment, exiting with a message on manifest or result errors.

    Raises:
        SystemExit: If a frozen manifest or run conflicts with the spec, or a needed result is missing.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser, args = parse_args()
    try:
        run_stage(parser, args)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(str(err)) from err


if __name__ == "__main__":
    main()
