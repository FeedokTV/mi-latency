"""Shared command line for every script: `--config PATH --seed INT`, recorded in each results row."""

import argparse
from collections.abc import Callable
from typing import Any

from mi_latency.config import load_config
from mi_latency.sysinfo import git_commit, library_versions

AddArguments = Callable[[argparse.ArgumentParser], None]


def parse_args(doc: str | None, argv: list[str] | None = None,
               add_arguments: AddArguments | None = None) -> argparse.Namespace:
    """`doc` is the script's module docstring (first line = help); `add_arguments` adds script-specific options."""
    parser = argparse.ArgumentParser(description=(doc or "").strip().splitlines()[0] if doc else None)
    parser.add_argument("--config", required=True, help="experiment YAML in configs/")
    parser.add_argument("--seed", required=True, type=int, help="random seed; recorded even if the script is deterministic")
    if add_arguments is not None:
        add_arguments(parser)
    return parser.parse_args(argv)


def load_run_args(doc: str | None, argv: list[str] | None = None, add_arguments: AddArguments | None = None
                  ) -> tuple[dict[str, Any], int, dict[str, Any], argparse.Namespace]:
    """As `load_run`, plus the parsed arguments."""
    args = parse_args(doc, argv, add_arguments)
    sha, dirty = git_commit()
    provenance = {"seed": args.seed, "config": str(args.config), "git_commit": sha, "git_dirty": dirty}
    provenance |= library_versions()
    return load_config(args.config), args.seed, provenance, args


def load_run(doc: str | None, argv: list[str] | None = None) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """(config, seed, provenance columns: seed, config, git commit and dirty flag, library versions)."""
    config, seed, provenance, _ = load_run_args(doc, argv)
    return config, seed, provenance
