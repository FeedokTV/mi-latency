"""Fitted models on disk: one pickle per model, loaded only if its SHA-256 matches the manifest.

Pickle runs code when loaded, so only files this project wrote and whose hash is in a manifest are loaded.
"""

import hashlib
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from mi_latency.config import resolve_path

_CHUNK_BYTES = 1 << 20


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(model: Any, path: Path) -> str:
    """Pickle `model` to a new file at `path` (never overwrites) and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        pickle.dump(model, f, protocol=pickle.DEFAULT_PROTOCOL)
    return file_sha256(path)


def load_model(path: Path, sha256: str) -> Any:
    if (actual := file_sha256(path)) != sha256:
        raise ValueError(f"{path}: SHA-256 {actual} differs from the manifest's {sha256}")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_one_model(manifest: pd.DataFrame, subject: int, decoder: str, window_s: float) -> tuple[Any, str]:
    """(model, sha256) of one subject x decoder x window; exactly one manifest row must match."""
    entry = manifest[(manifest["subject"] == subject) & (manifest["decoder"] == decoder)
                     & (manifest["window_s"] == window_s)]
    if len(entry) != 1:
        raise ValueError(f"manifest has {len(entry)} entries for subject {subject}, {decoder}, {window_s} s")
    sha256 = entry["sha256"].iloc[0]
    return load_model(resolve_path(entry["model_file"].iloc[0]), sha256), sha256
