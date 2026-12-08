"""Experiment configs: one YAML file per experiment in `configs/`."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config into a dict. The top level must be a mapping."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: top level of a config must be a mapping, got {type(config).__name__}")
    return config


def resolve_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    """Absolute paths stay as they are; relative ones are taken from the repository root, not the cwd."""
    path = Path(path)
    return path if path.is_absolute() else root / path
