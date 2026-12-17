"""Per-invocation run traces and atomic publication of finished artifacts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import TracebackType
from typing import Any
from uuid import uuid4

import torch

PACKAGES = ("torch", "transformers", "peft", "datasets", "tokenizers", "ngram-transfer")
SLURM_VARIABLES = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")

logger = logging.getLogger(__name__)


def _git_state() -> dict | None:
    """Read the working tree's commit and status.

    Returns:
        The commit and ``git status`` lines, or None outside a git checkout.
    """
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--branch"], capture_output=True, text=True, check=True
        )
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit.stdout.strip(), "status": status.stdout.splitlines()}


def runtime(device: torch.device) -> dict:
    """Describe the software, git state, and device that an attempt runs on.

    Args:
        device: Device the attempt uses.

    Returns:
        Python and platform versions, installed package versions, the device,
        the CUDA version, git state when available, and GPU properties on CUDA.
    """
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "torch_cuda_version": torch.version.cuda,
    }

    git = _git_state()
    if git is not None:
        info["git"] = git

    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        info["gpu"] = {
            "name": gpu.name,
            "total_memory_bytes": gpu.total_memory,
            "compute_capability": [gpu.major, gpu.minor],
        }
    return info


def artifact(path: str | Path, *, digest: bool = False) -> dict:
    """Identify a file for the trace.

    Args:
        path: File to describe.
        digest: Also compute its SHA-256.

    Returns:
        The absolute path, size, and modification time, plus ``sha256`` if requested.
    """
    path = Path(path)
    stat = path.stat()
    info = {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    if digest:
        sha256 = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(chunk)
        info["sha256"] = sha256.hexdigest()
    return info


def gpu_memory(device: torch.device) -> dict | None:
    """Report current and peak CUDA memory.

    Args:
        device: Device to query.

    Returns:
        Allocated and reserved bytes, current and peak, or None on other devices.
    """
    if device.type != "cuda":
        return None
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


@contextmanager
def run_lock(directory: Path, *, blocking: bool = True) -> Generator[None, None, None]:
    """Serialize writers to a run directory across processes.

    When ``blocking`` is false and another process holds the lock, ``fcntl.flock``
    raises ``BlockingIOError``.

    Args:
        directory: Run directory to create and lock.
        blocking: Wait if another process holds the run lock.

    Yields:
        Control while the run lock is held.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(lock, mode)
        yield


@contextmanager
def atomic_path(destination: str | Path) -> Generator[Path, None, None]:
    """Stage a file that replaces ``destination`` only if the block succeeds.

    The temporary file lives in the destination directory, so the final
    ``os.replace`` is atomic. On error the temporary file is removed and
    ``destination`` is left unchanged.

    Args:
        destination: Final file path. Its parent directories are created.

    Yields:
        The temporary path to write.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
        staged = Path(stream.name)

    try:
        yield staged
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: File to read.

    Returns:
        The parsed value.
    """
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    """Write a value as indented JSON, atomically.

    Args:
        path: Destination file.
        value: JSON-serializable value.
    """
    with atomic_path(path) as staged:
        staged.write_text(json.dumps(value, indent=2) + "\n")


def publish_file(source: str | Path, destination: str | Path) -> None:
    """Atomically copy a complete artifact to its stable path, keeping the source.

    Args:
        source: Finished file, usually inside a trace.
        destination: Stable path to replace.
    """
    with atomic_path(destination) as staged:
        shutil.copyfile(source, staged)


class RunTrace:
    """An independent directory and JSONL event stream for one invocation.

    Use as a context manager. Entering creates
    ``<root>/traces/<UTC time>-<operation>-<id>/`` and records a ``started``
    event with the working directory, command line, Slurm IDs, and
    ``metadata``. Leaving records ``completed``, or ``failed`` with the
    traceback; exceptions still propagate.

    Attributes:
        path: This attempt's trace directory.
    """

    def __init__(self, root: str | Path, operation: str, **metadata) -> None:
        """Name this attempt's trace directory.

        Args:
            root: Directory that holds the ``traces/`` folder.
            operation: Short name of the invocation, such as ``train``.
            **metadata: Extra fields for the ``started`` event.
        """
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        self.path = Path(root) / "traces" / f"{timestamp}-{operation}-{uuid4().hex[:12]}"
        self.operation = operation
        self.metadata = metadata

    def __enter__(self) -> RunTrace:
        """Create the trace directory and record that the attempt started.

        Returns:
            This trace.
        """
        self.path.mkdir(parents=True)
        self.stream = (self.path / "events.jsonl").open("x", encoding="utf-8")
        self.start = time.perf_counter()

        slurm = {key: os.environ[key] for key in SLURM_VARIABLES if key in os.environ}
        self.event(
            "started", operation=self.operation, cwd=str(Path.cwd()), argv=sys.argv, slurm=slurm, **self.metadata
        )
        logger.info("%s trace: %s", self.operation, self.path)
        return self

    def event(self, kind: str, **fields) -> None:
        """Append one event and flush it.

        Args:
            kind: Event name.
            **fields: JSON-serializable event fields. Other values are stored with ``str``.
        """
        record = {
            "event": kind,
            "utc": datetime.now(UTC).isoformat(),
            "elapsed_s": time.perf_counter() - self.start,
            **fields,
        }
        self.stream.write(json.dumps(record, default=str) + "\n")
        self.stream.flush()

    @contextmanager
    def predictions(self, filename: str) -> Generator[tuple[Path, Callable[[list[dict]], None]], None, None]:
        """Open a file in the trace for incremental prediction writes.

        Each ``save_batch(rows)`` call appends the rows as JSONL, flushes them,
        and records a ``prediction_batch`` event, so an interrupted attempt
        keeps every completed batch. The file must not exist yet; opening it
        again in the same trace raises ``FileExistsError``.

        Args:
            filename: Path relative to the trace directory.

        Yields:
            ``(path, save_batch)``.
        """
        path = self.path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            count = 0

            def save_batch(rows: list[dict]) -> None:
                """Append rows to the file, flush it, and record a trace event.

                Args:
                    rows: JSON-serializable prediction records.
                """
                nonlocal count
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                count += len(rows)
                self.event("prediction_batch", file=str(path), batch_items=len(rows), items_written=count)

            yield path, save_batch

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Record completion or failure, then close the event stream.

        Args:
            exc_type: Exception type, or None when the attempt succeeded.
            exc: Exception instance, or None when the attempt succeeded.
            tb: Traceback, or None when the attempt succeeded.

        Raises:
            RuntimeError: If a failure is reported without its type or traceback.
        """
        if exc is None:
            kind, fields = "completed", {}
        else:
            if exc_type is None or tb is None:
                raise RuntimeError("A failed attempt is missing its exception type or traceback")

            details = "".join(traceback.format_exception(exc_type, exc, tb))
            kind, fields = "failed", {"error_type": exc_type.__name__, "error": str(exc), "traceback": details}

        try:
            self.event(kind, **fields)
        finally:
            self.stream.close()
