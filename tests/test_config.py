from pathlib import Path

import pytest

from mi_latency.config import REPO_ROOT, load_config, resolve_path


def test_load_config_mapping(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("dataset:\n  name: X\n  subjects: [1, 2]\n", encoding="utf-8")
    assert load_config(path) == {"dataset": {"name": "X", "subjects": [1, 2]}}


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "just a string\n"])
def test_load_config_rejects_non_mapping(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "absent.yaml")


def test_resolve_path_relative_uses_repo_root():
    assert resolve_path("data") == REPO_ROOT / "data"


def test_resolve_path_absolute_unchanged(tmp_path):
    assert resolve_path(tmp_path) == tmp_path


def test_resolve_path_custom_root(tmp_path):
    assert resolve_path(Path("a/b"), root=tmp_path) == tmp_path / "a" / "b"


def test_repo_root_contains_pyproject():
    assert (REPO_ROOT / "pyproject.toml").is_file()
