#!/usr/bin/env python3
"""Train one condition (architecture x strategy) at one learning rate and seed."""

import argparse
import json
import logging
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from ngram_transfer.checkpoint import PENDING_UPLOAD, publish_pending
from ngram_transfer.config import add_common_args, load_config, read_config
from ngram_transfer.device import pick_device
from ngram_transfer.model import build_model
from ngram_transfer.observability import RunTrace, artifact, run_lock, runtime
from ngram_transfer.train import TrainConfig, train


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed options.
    """
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--output")
    ap.add_argument("--job-managed", action="store_true", help=argparse.SUPPRESS)

    ap.add_argument(
        "--upload-best", action="store_true", help="capture the best weights for Hugging Face even with save=none"
    )

    return ap.parse_args()


def data_artifacts(tcfg: TrainConfig) -> dict:
    """Identify the training, dev, and trajectory files with their digests.

    Args:
        tcfg: Training settings.

    Returns:
        One artifact record per data file in use.
    """
    data = {"train": artifact(tcfg.train_path, digest=True), "dev": artifact(tcfg.dev_path, digest=True)}
    if tcfg.trajectory_path:
        data["trajectory"] = artifact(tcfg.trajectory_path, digest=True)
    return data


def main() -> None:
    """Train the configured condition inside its own trace.

    Raises:
        ValueError: If a pending upload in the output directory belongs to a different configuration.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    raw_config = read_config(args.config)

    mcfg, tcfg, raw = load_config(raw_config, arch=args.arch, strategy=args.strategy, overrides=args.set)
    if args.lr is not None:
        tcfg.lr = args.lr
    if args.seed is not None:
        tcfg.seed = args.seed
    tcfg.output_dir = args.output or f"runs/{mcfg.arch}_{mcfg.strategy}/lr{tcfg.lr:g}_seed{tcfg.seed}"

    out_dir = Path(tcfg.output_dir)
    lock = nullcontext() if args.job_managed else run_lock(out_dir)

    with lock, RunTrace(out_dir, "train", model=raw["model"], train=asdict(tcfg)) as trace:
        if (out_dir / PENDING_UPLOAD).is_file():
            recorded = json.loads((out_dir / "config.json").read_text())

            if recorded["model"] != raw["model"] or recorded["train"] != asdict(tcfg):
                raise ValueError(f"Pending checkpoint upload in {out_dir} belongs to a different configuration")

            result = publish_pending(out_dir, trace)
            print(json.dumps({"best": result["best"]}))
            return

        device = pick_device(args.device)
        trace.event("environment", runtime=runtime(device), data=data_artifacts(tcfg))

        # The seed also fixes the initialization of the added Engram or FFN parameters.
        torch.manual_seed(tcfg.seed)
        qa = build_model(mcfg, device=device)
        params = qa.param_summary()
        trace.event("model_loaded", params=params, resolved_revision=getattr(qa.lm.config, "_commit_hash", None))

        condition = f"{mcfg.arch}/{mcfg.strategy}"
        print(json.dumps({"condition": condition, "device": str(device), "output": tcfg.output_dir, "params": params}))

        result = train(qa, tcfg, trace, extra_config={"model": raw["model"]}, upload_best=args.upload_best)
        print(json.dumps({"best": result["best"]}))


if __name__ == "__main__":
    main()
