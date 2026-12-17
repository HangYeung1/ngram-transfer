"""The device a run executes on."""

from __future__ import annotations

from contextlib import AbstractContextManager

import torch


def pick_device(name: str | None) -> torch.device:
    """Choose the compute device.

    Args:
        name: Explicit device name such as ``"cuda:1"``, or None.

    Returns:
        The named device, else the first available of CUDA, MPS, and CPU.
    """
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parameter_device(module: torch.nn.Module) -> torch.device:
    """Return the device of a module's first parameter.

    Args:
        module: Module to inspect.

    Returns:
        The device of its first parameter.
    """
    return next(module.parameters()).device


def synchronize(device: torch.device) -> None:
    """Wait until work queued on ``device`` has finished.

    Args:
        device: Device to wait for.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def release_mps_cache(device: torch.device) -> None:
    """Return unused MPS cached blocks.

    Args:
        device: Device whose cache to free.
    """
    if device.type == "mps":
        torch.mps.empty_cache()


def release_cuda_cache(device: torch.device) -> None:
    """Return reserved CUDA blocks.

    Args:
        device: Device whose cache to free.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()


def reset_peak_memory(device: torch.device) -> None:
    """Start a new CUDA peak-memory interval.

    Args:
        device: Device to reset.
    """
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_bytes(device: torch.device) -> int | None:
    """Return the CUDA bytes allocated at the peak since the last reset.

    Args:
        device: Device to query.

    Returns:
        The peak, or None when ``device`` is not a CUDA device.
    """
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device)


def fork_device_rng(device: torch.device) -> AbstractContextManager[None]:
    """Fork the CPU generator and the generator of ``device``.

    Args:
        device: Device whose generator to restore.

    Returns:
        A context manager that restores those generators on exit.
    """
    if device.type == "cpu":
        return torch.random.fork_rng(devices=[], device_type="cpu")
    return torch.random.fork_rng(devices=[device], device_type=device.type)
