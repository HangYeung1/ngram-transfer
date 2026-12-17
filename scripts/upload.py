#!/usr/bin/env python3
"""Upload queued checkpoints from a run directory or an experiment root."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from huggingface_hub import HfApi

from ngram_transfer.checkpoint import PENDING_UPLOAD, checkpoint_bucket, checkpoint_path, publish_result
from ngram_transfer.observability import RunTrace, run_lock

logger = logging.getLogger(__name__)


def _upload(out_dir: Path, trace: RunTrace) -> dict:
    """Upload a staged checkpoint and update its result while holding the run lock.

    Args:
        out_dir: Run directory containing the pending upload record.
        trace: Trace of the current attempt.

    Returns:
        The training result with its bucket location.

    Raises:
        ValueError: If the pending upload has no recorded or configured bucket.
    """
    pending_path = out_dir / PENDING_UPLOAD
    pending = json.loads(pending_path.read_text())
    bucket_id = pending.get("bucket_id") or checkpoint_bucket()
    if not bucket_id:
        raise ValueError("Set HF_CHECKPOINT_BUCKET to upload the pending checkpoint")

    result = pending["result"]
    path = checkpoint_path(out_dir, result)
    remote = pending["remote"]
    checkpoint_key = f"{remote}/checkpoints/{path.name}"

    location = {
        "bucket_id": bucket_id,
        "path": checkpoint_key,
        "uri": f"hf://buckets/{bucket_id}/{checkpoint_key}",
    }

    result_path = out_dir / "result.json"
    published = json.loads(result_path.read_text()) if result_path.is_file() else {}

    if published.get("hub_checkpoint") == location:
        result = published
    else:
        logger.info("Uploading checkpoint %s to bucket %s/%s", path, bucket_id, checkpoint_key)
        HfApi().batch_bucket_files(
            bucket_id=bucket_id,
            add=[(out_dir / "config.json", f"{remote}/config.json"), (path, checkpoint_key)],
        )

        result["hub_checkpoint"] = location
        trace.event("checkpoint_uploaded", **location)
        publish_result(result, out_dir, trace)

    if pending["remove_local"]:
        path.unlink(missing_ok=True)
    pending_path.unlink()
    return result


def upload_pending(root: Path) -> int:
    """Upload available checkpoints and leave failed uploads queued.

    Args:
        root: Run directory or parent directory to scan for pending uploads.

    Returns:
        The number of uploads that failed or whose run lock was busy.
    """
    remaining = 0
    for pending in sorted(root.rglob(PENDING_UPLOAD)):
        try:
            with run_lock(pending.parent, blocking=False):
                if pending.is_file():
                    with RunTrace(pending.parent, "checkpoint-upload") as trace:
                        _upload(pending.parent, trace)

        except BlockingIOError:
            remaining += 1
        except Exception:
            remaining += 1
            logger.exception("Checkpoint upload failed for %s", pending.parent)

    return remaining


def main() -> None:
    """Drain queued uploads once or keep watching for new checkpoints.

    Raises:
        SystemExit: If the root is missing, or a one-shot pass still has pending uploads.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="run directory or experiment root")
    parser.add_argument("--watch", action="store_true", help="keep scanning and retry failed uploads every 30 seconds")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.root.is_dir():
        parser.error(f"Run directory does not exist: {args.root}")

    while True:
        remaining = upload_pending(args.root)
        if not args.watch:
            raise SystemExit(int(remaining > 0))
        time.sleep(30)


if __name__ == "__main__":
    main()
