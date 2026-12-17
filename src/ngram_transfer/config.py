"""YAML config loading with command-line overrides."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import fields
from pathlib import Path

import yaml

from .model import ARCHES, STRATEGIES, ModelConfig
from .train import TrainConfig


def _parse_value(text: str):
    """Parse an override value as JSON, falling back to YAML for bare strings.

    Args:
        text: Value text from ``--set``.

    Returns:
        The parsed value.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return yaml.safe_load(text)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    """Add the config file, condition, override, and device options.

    Args:
        ap: Parser to extend in place.
    """
    ap.add_argument("--config", required=True, help="training config")
    ap.add_argument("--arch", choices=ARCHES)
    ap.add_argument("--strategy", choices=STRATEGIES)

    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override any config value, e.g. --set train.exposure=320",
    )
    ap.add_argument("--device", default=None, help="torch device; default is CUDA, then MPS, then CPU")


def _apply_override(raw: dict, item: str) -> None:
    """Set one nested value from a ``SECTION.KEY=VALUE`` string.

    Args:
        raw: Config dict, modified in place.
        item: Override text. Missing intermediate sections are created.
    """
    key, value = item.split("=", 1)
    node = raw
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = _parse_value(value)


def read_config(path: str | Path) -> dict:
    """Read a YAML mapping, or JSON when the suffix is ``.json``.

    Args:
        path: Config file.

    Returns:
        The parsed mapping.
    """
    path = Path(path)
    with path.open() as stream:
        if path.suffix == ".json":
            return json.load(stream)
        return yaml.safe_load(stream)


def load_config(
    raw: dict, *, arch: str | None = None, strategy: str | None = None, overrides: list[str] | None = None
) -> tuple[ModelConfig, TrainConfig, dict]:
    """Apply overrides to a config mapping and validate it.

    ``arch`` and ``strategy`` replace the model fields. Each override is
    ``SECTION.KEY=VALUE``, parsed as JSON, then YAML.

    Args:
        raw: Config mapping.
        arch: Model architecture override, or None.
        strategy: Training strategy override, or None.
        overrides: ``SECTION.KEY=VALUE`` replacements.

    Returns:
        The validated model config, training config, and merged mapping.

    Raises:
        ValueError: If a training key is unknown or a value is invalid.
    """
    raw = copy.deepcopy(raw)
    if arch:
        raw["model"]["arch"] = arch
    if strategy:
        raw["model"]["strategy"] = strategy
    for item in overrides or []:
        _apply_override(raw, item)

    unknown = set(raw.get("train", {})) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"unknown train settings: {sorted(unknown)}")
    return ModelConfig(**raw["model"]), TrainConfig(**raw.get("train", {})), raw
