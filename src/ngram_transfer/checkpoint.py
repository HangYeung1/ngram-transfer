"""Publish training results and queue checkpoint uploads."""

import json
import os
import shutil
from errno import ENOSPC
from pathlib import Path

from .observability import RunTrace, atomic_path, publish_file

PENDING_UPLOAD = "pending_checkpoint_upload.json"


def checkpoint_path(run: Path, result: dict) -> Path:
    """Return the selected checkpoint path of a run.

    Args:
        run: Run directory.
        result: The run's ``result.json``.

    Returns:
        The checkpoint file under ``run/checkpoints``.
    """
    return run / "checkpoints" / Path(result["best"]["checkpoint"]).name


def ensure_checkpoint_space(directory: Path, weights_bytes: int) -> None:
    """Check available space for one atomic checkpoint write.

    Args:
        directory: Existing directory on the checkpoint filesystem.
        weights_bytes: Size of the trainable tensors before serialization.

    Raises:
        OSError: If free space is below the tensor size plus serialization headroom.
    """
    required = weights_bytes + max(64 * 1024**2, weights_bytes // 100)
    available = shutil.disk_usage(directory).free
    if available < required:
        message = f"Checkpoint needs {required:,} bytes but only {available:,} bytes are free"
        raise OSError(ENOSPC, message, str(directory))


def checkpoint_bucket() -> str | None:
    """Read and validate the configured checkpoint destination.

    Returns:
        The namespace-qualified bucket ID, or None for local-only runs.

    Raises:
        ValueError: If the destination does not have a valid owner and bucket name.
    """
    bucket_id = os.environ.get("HF_CHECKPOINT_BUCKET")
    if not bucket_id:
        return None
    owner, separator, name = bucket_id.partition("/")
    if not separator or not owner or not name or "/" in name:
        raise ValueError("HF_CHECKPOINT_BUCKET must use owner/bucket-name")
    return bucket_id


def publish_result(result: dict, out_dir: Path, trace: RunTrace) -> None:
    """Write ``result.json`` into the trace, publish it to the run, and record it.

    Args:
        result: Training result.
        out_dir: Run directory.
        trace: Trace of this training attempt.
    """
    result_path = trace.path / "result.json"
    result_path.write_text(json.dumps(result, indent=2))
    publish_file(result_path, out_dir / "result.json")
    trace.event("training_result", **result)


def publish_training_result(
    result: dict, out_dir: Path, trace: RunTrace, *, bucket_id: str | None, remove_local: bool
) -> dict:
    """Publish a local result after recording any pending Hub upload.

    Args:
        result: Training result.
        out_dir: Run directory containing the saved artifacts.
        trace: Trace of this training attempt.
        bucket_id: Validated bucket ID if a checkpoint was saved for upload.
        remove_local: Remove the checkpoint after successful publication.

    Returns:
        The published training result.
    """
    if bucket_id:
        pending = {
            "result": result,
            "remote": f"runs/{out_dir.resolve().name}/{trace.path.name}",
            "bucket_id": bucket_id,
            "remove_local": remove_local,
        }

        with atomic_path(out_dir / PENDING_UPLOAD) as staged:
            staged.write_text(json.dumps(pending, indent=2))
        trace.event("checkpoint_upload_queued", bucket_id=bucket_id)

    publish_result(result, out_dir, trace)
    return result


def publish_pending(out_dir: Path, trace: RunTrace) -> dict:
    """Publish the local result from an interrupted handoff while holding the run lock.

    Args:
        out_dir: Run directory containing the pending upload record.
        trace: Trace for the command resuming the run.

    Returns:
        The selected checkpoint and training metrics stored in the upload record.
    """
    pending = json.loads((out_dir / PENDING_UPLOAD).read_text())
    result_path = out_dir / "result.json"
    if result_path.is_file():
        published = json.loads(result_path.read_text())
        if published.get("hub_checkpoint", {}).get("path", "").startswith(f"{pending['remote']}/"):
            return published

    result = pending["result"]
    publish_result(result, out_dir, trace)
    return result


def remove_after_upload(out_dir: Path) -> bool:
    """Mark a queued checkpoint for removal after upload.

    Call while holding the run lock, when evaluation no longer needs the weights.

    Args:
        out_dir: Run directory to check for a pending upload.

    Returns:
        Whether an upload is pending and will remove the checkpoint.
    """
    path = out_dir / PENDING_UPLOAD
    if not path.is_file():
        return False

    pending = json.loads(path.read_text())
    pending["remove_local"] = True
    with atomic_path(path) as staged:
        staged.write_text(json.dumps(pending, indent=2))
    return True
