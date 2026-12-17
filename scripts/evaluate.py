#!/usr/bin/env python3
"""Evaluate a trained run or the untouched base model on the locked test sets."""

from __future__ import annotations

import argparse
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ngram_transfer.data import fewshot_prefix, read_jsonl, split_path, to_examples
from ngram_transfer.device import pick_device, reset_peak_memory, synchronize
from ngram_transfer.evaluate import (
    generate_answers,
    hellaswag,
    measure_latency,
    qa_device,
    summarize,
    summarize_hellaswag,
)
from ngram_transfer.model import ModelConfig, QAModel, build_model
from ngram_transfer.observability import RunTrace, artifact, gpu_memory, publish_file, run_lock, runtime

MAX_NEW_TOKENS = 16
QA_SETS = ("triviaqa_test", "nq", "triviaqa_train_recall", "triviaqa_dev")


@dataclass
class Target:
    """What to evaluate and where to publish it.

    Attributes:
        model: Condition to rebuild.
        checkpoint: Saved trainable weights, or None for the untouched base model.
        name: Evaluation directory name (the checkpoint stem, or ``base``).
        out_dir: Directory for published predictions and ``metrics.json``.
        training: The run's training config, or None for the base model.
    """

    model: ModelConfig
    checkpoint: Path | None
    name: str
    out_dir: Path
    training: dict | None


def parse_args() -> argparse.Namespace:
    """Parse and validate the command line.

    Exactly one of ``--run`` and ``--base`` is required, and every name in
    ``--sets`` must be ``hellaswag`` or a name in ``QA_SETS``. Violations exit
    with a usage error.

    Returns:
        The parsed options, with ``sets`` split into a list of set names.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])

    target = ap.add_argument_group("what to evaluate")
    choice = target.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run", help="training run directory")
    choice.add_argument("--base", action="store_true", help="evaluate the untouched pretrained model")

    target.add_argument("--checkpoint", help="checkpoint file name with --run (default: the selected best)")
    target.add_argument("--model-name", default=ModelConfig.name, help="with --base")
    target.add_argument("--revision", default=ModelConfig.revision, help="with --base")

    sets = ap.add_argument_group("what to measure")
    sets.add_argument("--sets", default="triviaqa_test,nq,hellaswag,triviaqa_train_recall")
    sets.add_argument("--bypass", action="store_true", help="also evaluate with added memory disabled")
    sets.add_argument("--latency", action="store_true")

    sets.add_argument(
        "--fewshot",
        type=int,
        default=0,
        help="prepend the first K TriviaQA training questions as demonstrations (QA sets only)",
    )

    run = ap.add_argument_group("execution")
    run.add_argument("--output", help="evaluation root (default: <run>/eval, or runs/base with --base)")
    run.add_argument("--limit", type=int, default=None, help="debug: evaluate only the first N items")
    run.add_argument("--batch-size", type=int, default=64)

    run.add_argument("--device", default=None, help="torch device; default is CUDA, then MPS, then CPU")
    run.add_argument("--job-managed", action="store_true", help=argparse.SUPPRESS)

    args = ap.parse_args()
    args.sets = args.sets.split(",")
    unknown = sorted(set(args.sets) - {"hellaswag", *QA_SETS})
    if unknown:
        ap.error(f"unknown evaluation sets: {', '.join(unknown)}")
    if args.base and args.checkpoint:
        ap.error("--checkpoint requires --run")
    return args


def resolve_target(args: argparse.Namespace) -> Target:
    """Decide which model and checkpoint to evaluate.

    Args:
        args: Parsed options.

    Returns:
        The base model with ``--base``, else the run's selected checkpoint or ``--checkpoint``.
    """
    if args.base:
        model = ModelConfig(name=args.model_name, revision=args.revision, arch="original", strategy="full")
        return Target(model, None, "base", Path(args.output or "runs/base") / "base", None)

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    if args.checkpoint:
        ckpt = run / "checkpoints" / args.checkpoint
    else:
        ckpt = Path(json.loads((run / "result.json").read_text())["best"]["checkpoint"])

    out_dir = Path(args.output or run / "eval") / ckpt.stem
    return Target(ModelConfig(**cfg["model"]), ckpt, ckpt.stem, out_dir, cfg.get("train"))


def main() -> None:
    """Evaluate the requested target inside its own trace."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    device = pick_device(args.device)
    lock = run_lock(Path(args.run)) if args.run and not args.job_managed else nullcontext()

    with lock:
        target = resolve_target(args)
        with RunTrace(
            target.out_dir, "evaluate", model=asdict(target.model), options=vars(args), train=target.training
        ) as trace:
            evaluate(args, device, target, trace)


def fewshot_prompt(k: int, trace: RunTrace) -> str:
    """Build the few-shot prefix from the first ``k`` training questions and record it.

    Args:
        k: Number of demonstrations; 0 for none.
        trace: Trace of this evaluation.

    Returns:
        The prefix, or an empty string when ``k`` is 0.
    """
    if not k:
        return ""

    source = split_path("triviaqa_train")
    shots = read_jsonl(source)[:k]
    prefix = fewshot_prefix(shots)

    trace.event(
        "fewshot_prompt",
        item_ids=[row["id"] for row in shots],
        prompt_prefix=prefix,
        source=artifact(source, digest=True),
    )
    return prefix


def load_model(target: Target, device: torch.device, trace: RunTrace) -> QAModel:
    """Rebuild the condition, load its checkpoint, and record the load in the trace.

    Args:
        target: Model and checkpoint to load.
        device: Device for the weights.
        trace: Trace of this evaluation.

    Returns:
        The model, ready to evaluate.
    """
    torch.manual_seed(0)
    load_start = time.perf_counter()
    qa = build_model(target.model, device=device)
    if target.checkpoint:
        qa.load_trainable_state_dict(torch.load(target.checkpoint, map_location="cpu"))
    synchronize(device)

    trace.event(
        "model_loaded",
        duration_s=time.perf_counter() - load_start,
        params=qa.param_summary(),
        resolved_revision=getattr(qa.lm.config, "_commit_hash", None),
        gpu_memory=gpu_memory(device),
    )
    return qa


def evaluate_set(
    qa: QAModel, name: str, bypass: bool, args: argparse.Namespace, prefix: str, trace: RunTrace
) -> tuple[Path, dict]:
    """Score one evaluation set, with or without the added memory.

    Args:
        qa: Model to evaluate.
        name: ``hellaswag`` or a name in ``QA_SETS``.
        bypass: Disable the added modules while scoring.
        args: Parsed options (batch size and item limit).
        prefix: Few-shot prefix for QA prompts.
        trace: Trace of this evaluation.

    Returns:
        The prediction file inside the trace and the set's summary.
    """
    device = qa_device(qa)
    variant = "bypass" if bypass else "default"
    source = split_path(name)
    trace.event("dataset_started", dataset=name, variant=variant, source=artifact(source, digest=True))

    reset_peak_memory(device)

    start = time.perf_counter()
    rows = read_jsonl(source)[: args.limit]
    key = name + ("_bypass" if bypass else "")

    with trace.predictions(f"{key}.jsonl") as (path, save_batch), qa.bypass() if bypass else nullcontext():
        if name == "hellaswag":
            summary = summarize_hellaswag(hellaswag(qa, rows, args.batch_size, on_batch=save_batch))
        else:
            preds = generate_answers(
                qa, to_examples(rows), args.batch_size, MAX_NEW_TOKENS, prefix=prefix, on_batch=save_batch
            )
            summary = summarize(preds)

    synchronize(device)

    trace.event(
        "dataset_completed",
        dataset=name,
        variant=variant,
        duration_s=time.perf_counter() - start,
        metrics=summary,
        predictions=artifact(path),
        gpu_memory=gpu_memory(device),
    )

    print(key, json.dumps(summary), flush=True)
    return path, summary


def evaluate(args: argparse.Namespace, device: torch.device, target: Target, trace: RunTrace) -> None:
    """Score every requested set (and its bypass variant), then publish predictions and metrics.

    Args:
        args: Parsed options.
        device: Device for the model.
        target: What to evaluate and where to publish it.
        trace: Trace of this evaluation.
    """
    trace.event(
        "environment",
        runtime=runtime(device),
        checkpoint=artifact(target.checkpoint) if target.checkpoint else None,
        qa_generation={"seed": 0, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
    )

    prefix = fewshot_prompt(args.fewshot, trace)
    qa = load_model(target, device, trace)

    variants = [False, True] if args.bypass and qa.additions is not None else [False]
    metrics = {
        "fewshot": args.fewshot,
        "checkpoint": target.name,
        "condition": f"{target.model.arch}/{target.model.strategy}",
        "params": qa.param_summary(),
        "trace": str(trace.path),
    }

    outputs = []
    for bypass in variants:
        for name in args.sets:
            path, metrics[path.stem] = evaluate_set(qa, name, bypass, args, prefix, trace)
            outputs.append(path)

    if args.latency:
        ex = to_examples(read_jsonl(split_path("triviaqa_test")))
        metrics["latency"] = measure_latency(qa, ex)
        trace.event("latency", **metrics["latency"], gpu_memory=gpu_memory(device))

    metrics_path = trace.path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    for output in [*outputs, metrics_path]:
        publish_file(output, target.out_dir / output.name)


if __name__ == "__main__":
    main()
