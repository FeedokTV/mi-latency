"""Tests for the session-T learning-curve script."""

import copy
import hashlib

import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import extract_windows
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts import learning_curve
from mi_latency.scripts.learning_curve import check_train_runs, curve_decoders, subject_curve

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")["decoders"]
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
N_EEG, N_RUNS = 10, 6  # CSP keeps 8 components, so more than 8 channels
CODES = [1, 2, 3, 4, 4, 3, 2, 1]
FAST = {"max_epochs": 2, "batch_size": 4}


def make_run(seed: int) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    onsets = ((1.0 + 8.0 * np.arange(len(CODES))) * SFREQ).astype(int)
    n_times = onsets[-1] + int(8.0 * SFREQ)
    stim = np.zeros(n_times)
    stim[onsets] = CODES
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["STI"], SFREQ, ch_types=["eeg"] * N_EEG + ["stim"])
    return mne.io.RawArray(np.vstack([rng.standard_normal((N_EEG, n_times)) * 1e-5, stim]), info, verbose=False)


def fast_decoders() -> dict:
    return {name: params | (FAST if name in CONFIG["decoders"] else {})
            for name, params in curve_decoders(CONFIG).items()}


def fingerprints(X) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X}


def test_config_uses_training_session_grid_windows_and_valid_run_counts():
    curve = CONFIG["learning_curve"]
    assert curve["sessions"] == CONFIG["dataset"]["train_sessions"]
    assert set(curve["windows_s"]) <= set(CONFIG["windows"]["lengths_s"])
    check_train_runs(curve["n_train_runs"], N_RUNS)
    assert curve["deep_overrides"] == {"validation_runs": 0, "patience": None, "drop_last": False,
                                       "recompute_bn": True}


def test_curve_decoders_take_classical_settings_unchanged_and_override_deep_ones():
    decoders = curve_decoders(CONFIG)
    assert set(decoders) == set(CLASSICAL) | set(CONFIG["decoders"])
    for name in CLASSICAL:
        assert decoders[name] == CLASSICAL[name]
    for name, params in CONFIG["decoders"].items():
        assert decoders[name] == params | CONFIG["learning_curve"]["deep_overrides"]


def test_curve_decoders_refuse_a_name_in_both_configs(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["decoders"]["csp_lda"] = config["decoders"]["eegnet"]
    with pytest.raises(ValueError, match="both configs"):
        curve_decoders(config)


@pytest.mark.parametrize("n_train_runs", [[], [0, 1], [1, 6], [6]])
def test_impossible_run_counts_are_refused(n_train_runs):
    with pytest.raises(ValueError, match="n_train_runs"):
        check_train_runs(n_train_runs, N_RUNS)


def run_fingerprints(runs, config, length_s) -> list[set[str]]:
    pre, dataset = config["preprocessing"], config["dataset"]
    start = dataset["cue_s"] + config["windows"]["offset_s"]
    out = []
    for raw in runs:
        filtered = preprocess_raw(raw, *pre["band_hz"], pre["filter_order"])
        trials = extract_windows([filtered], EVENT_ID, start, length_s, (dataset["cue_s"], dataset["imagery_end_s"]),
                                 config["artifacts"]["annotation"])
        out.append(fingerprints(trials.X))
    return out


def test_training_uses_runs_1_to_k_and_testing_the_last_run_only(monkeypatch):
    seen = []

    class Spy:
        requires_run = False

        def fit(self, X, y):
            seen.append({"train": fingerprints(X)})
            self.label = y[0]
            return self

        def predict(self, X):
            seen[-1]["test"] = fingerprints(X)
            return np.full(len(X), self.label)

    monkeypatch.setattr(learning_curve, "make_decoder", lambda name, params, seed: Spy())
    runs = [make_run(i) for i in range(N_RUNS)]
    config = copy.deepcopy(CONFIG)
    config["learning_curve"]["windows_s"] = [0.5]
    rows = subject_curve(runs, EVENT_ID, config, {"spy": {}}, seed=0)
    per_run = run_fingerprints(runs, config, 0.5)

    assert [row["n_train_runs"] for row in rows] == config["learning_curve"]["n_train_runs"]
    for row, call in zip(rows, seen, strict=True):
        k = row["n_train_runs"]
        assert call["train"] == set().union(*per_run[:k])
        assert call["test"] == per_run[-1]
        assert not call["train"] & call["test"]
        assert row["n_train"] == k * len(CODES) and row["n_trials"] == len(CODES) and row["test_run"] == N_RUNS


def test_rows_and_deep_training_columns():
    runs = [make_run(i) for i in range(N_RUNS)]
    config = copy.deepcopy(CONFIG)
    config["learning_curve"]["windows_s"] = [0.5]
    config["learning_curve"]["n_train_runs"] = [1, 5]
    rows = pd.DataFrame(subject_curve(runs, EVENT_ID, config, fast_decoders(), seed=0))
    assert len(rows) == 2 * 4
    deep = rows[rows.decoder.isin(list(CONFIG["decoders"]))]
    assert (deep.n_valid == 0).all() and (deep.n_fit == deep.n_train).all()
    assert (deep.best_epoch == deep.n_epochs).all() and (deep.n_epochs == FAST["max_epochs"]).all()
    assert (deep.n_steps == FAST["max_epochs"] * np.ceil(deep.n_train / FAST["batch_size"])).all()  # no drop_last
    assert deep.recompute_bn.all() and not deep.drop_last.any()


def write_config(config: dict, tmp_path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def test_refuses_test_session_and_foreign_seed(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded")

    monkeypatch.setattr(learning_curve, "load_runs", refuse)
    config = copy.deepcopy(CONFIG)
    config["learning_curve"]["sessions"] = ["0train", "1test"]
    with pytest.raises(ValueError, match="test-only"):
        learning_curve.main(["--config", write_config(config, tmp_path), "--seed", "0"])
    with pytest.raises(ValueError, match="not in this run's seeds"):
        learning_curve.main(["--config", write_config(CONFIG, tmp_path), "--seed", "1"])


def test_main_never_touches_session_e_and_writes_rows(tmp_path, monkeypatch):
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"session E was touched ({name})")

    class FakeDataset:
        event_id = EVENT_ID

    sessions = {"0train": [make_run(i) for i in range(N_RUNS)], "1test": [Untouchable()]}
    monkeypatch.setattr(learning_curve, "get_dataset", lambda name, **options: FakeDataset())
    monkeypatch.setattr(learning_curve, "load_runs", lambda dataset, subject, cfg: sessions)
    config = copy.deepcopy(CONFIG)
    config["dataset"]["subjects"] = [1]
    config["learning_curve"]["windows_s"] = [0.5]
    config["learning_curve"]["n_train_runs"] = [1, 2]
    config["learning_curve"]["output"] = str(tmp_path / "curve_seed{seed}.csv")
    for params in config["decoders"].values():
        params.update(FAST)
    learning_curve.main(["--config", write_config(config, tmp_path), "--seed", "0"])
    table = pd.read_csv(tmp_path / "curve_seed0.csv")
    assert len(table) == 2 * 4
    assert {"subject", "seed", "git_commit", "git_dirty", "pkg_torch", "accuracy", "kappa"} <= set(table.columns)
