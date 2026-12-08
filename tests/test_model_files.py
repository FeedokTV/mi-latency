"""Tests for saving and loading model files."""

import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.decoders import make_decide, make_decoder
from mi_latency.model_files import file_sha256, load_model, load_one_model, save_model
from mi_latency.scripts.run_latency import source_configs

_, DECODERS, _ = source_configs(load_config(REPO_ROOT / "configs" / "latency_2a.yaml"))
N_CHANNELS, N_SAMPLES, N_RUNS, N_PER_CLASS, VOLTS = 22, 125, 6, 12, 1e-5


def synthetic():
    rng = np.random.default_rng(0)
    gain = np.ones((4, N_CHANNELS))
    for c in range(4):
        gain[c, 2 * c:2 * c + 2] = 1.5
    y = np.repeat(np.arange(4), N_PER_CLASS)
    X = rng.standard_normal((len(y), N_CHANNELS, N_SAMPLES)) * gain[y][:, :, None] * VOLTS
    run = np.repeat(np.arange(N_RUNS), len(y) // N_RUNS)
    order = rng.permutation(len(y))
    return X[order], np.array(["left_hand", "right_hand", "feet", "tongue"])[y][order], run


def test_sha256_of_known_bytes(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_sha256_of_an_empty_file(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert file_sha256(path) == hashlib.sha256(b"").hexdigest()


DEEP = ("eegnet", "shallow")


@pytest.mark.parametrize("name", ["csp_lda", "tangent_space", *DEEP])
def test_saved_model_loads_back_with_the_same_labels(tmp_path, name):
    X, y, run = synthetic()
    params = DECODERS[name] | ({"max_epochs": 2} if name in DEEP else {})
    model = make_decoder(name, params, seed=0)
    model.fit(X, y, run) if name in DEEP else model.fit(X, y)
    path = tmp_path / "sub" / f"{name}.pkl"  # missing parent folders are created
    sha = save_model(model, path)
    assert sha == file_sha256(path)
    loaded = load_model(path, sha)
    assert np.array_equal(loaded.predict(X), model.predict(X))
    decide = make_decide(loaded)
    assert [decide(x) for x in X] == list(model.predict(X))


@pytest.mark.parametrize("name", DEEP)
def test_deep_model_loads_back_with_the_same_weights_in_eval_mode(tmp_path, name):
    X, y, run = synthetic()
    model = make_decoder(name, DECODERS[name] | {"max_epochs": 2}, seed=0).fit(X, y, run)
    loaded = load_model(tmp_path / "m.pkl", save_model(model, tmp_path / "m.pkl"))
    before, after = model.net_.module_.state_dict(), loaded.net_.module_.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert not loaded.net_.module_.training  # dropout off for decide()
    assert loaded.training_summary() == model.training_summary()
    assert loaded.get_params() == model.get_params()


def test_existing_file_is_never_overwritten(tmp_path):
    path = tmp_path / "m.pkl"
    path.write_bytes(b"earlier")
    with pytest.raises(FileExistsError):
        save_model({"a": 1}, path)
    assert path.read_bytes() == b"earlier"


def test_changed_file_is_refused(tmp_path):
    path = tmp_path / "m.pkl"
    sha = save_model({"a": 1}, path)
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="differs from the manifest"):
        load_model(path, sha)


def test_wrong_hash_is_refused_before_unpickling(tmp_path):
    path = tmp_path / "m.pkl"
    path.write_bytes(b"not a pickle")  # would raise UnpicklingError if it were loaded
    with pytest.raises(ValueError, match="differs from the manifest"):
        load_model(path, "0" * 64)


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.pkl", "0" * 64)


# --- one model by manifest row (real-time replay consumer) -------------------------------------------------

def manifest_for(tmp_path, model, rows=1):
    path = tmp_path / "m.pkl"
    sha = save_model(model, path)
    return pd.DataFrame([{"subject": 1, "decoder": "csp_lda", "window_s": 0.5, "model_file": path.as_posix(),
                          "sha256": sha}] * rows), sha


def test_load_one_model_by_manifest_row(tmp_path):
    X, y, _ = synthetic()
    model = make_decoder("csp_lda", DECODERS["csp_lda"], seed=0).fit(X, y)
    manifest, sha = manifest_for(tmp_path, model)
    loaded, loaded_sha = load_one_model(manifest, subject=1, decoder="csp_lda", window_s=0.5)
    assert loaded_sha == sha
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_load_one_model_needs_exactly_one_row_and_the_right_hash(tmp_path):
    manifest, _ = manifest_for(tmp_path, {"weights": [1, 2]})
    with pytest.raises(ValueError, match="0 entries"):
        load_one_model(manifest, subject=2, decoder="csp_lda", window_s=0.5)
    with pytest.raises(ValueError, match="2 entries"):
        load_one_model(pd.concat([manifest, manifest]), subject=1, decoder="csp_lda", window_s=0.5)
    with pytest.raises(ValueError, match="differs from the manifest"):
        load_one_model(manifest.assign(sha256="0" * 64), subject=1, decoder="csp_lda", window_s=0.5)
