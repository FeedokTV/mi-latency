"""Integration test of the EOG-regression sensitivity run on synthetic data."""

import copy
import hashlib
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import run_offline, run_offline_eogreg

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
TRAIN, TEST = CONFIG["dataset"]["train_sessions"][0], CONFIG["dataset"]["test_sessions"][0]
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0


def make_run(seed: int, codes: list[int] | None) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    n_times = int((1 + 8 * len(codes or [0])) * SFREQ) + 1000
    data = rng.standard_normal((8, n_times)) * 1e-5
    data[-1] = 0
    for i, code in enumerate(codes or []):
        data[-1, int((1 + 8 * i) * SFREQ)] = code
    info = mne.create_info([f"EEG{i}" for i in range(4)] + ["EOG1", "EOG2", "EOG3", "STI"], SFREQ,
                           ["eeg"] * 4 + ["eog"] * 3 + ["stim"])
    return mne.io.RawArray(data, info, verbose=False)


def sessions_with(test_seed: int):
    codes = [1, 2, 3, 4, 4, 3, 2, 1]
    return {TRAIN: [make_run(1, codes), make_run(2, codes[::-1])],
            TEST: [make_run(test_seed, codes[2:] + codes[:2]), make_run(test_seed + 1, codes)]}


class FakeDataset:
    event_id = EVENT_ID

    def data_path(self, subject):
        return [f"/fake/A{subject:02d}T.mat", f"/fake/A{subject:02d}E.mat"]


class SpyModel:
    def __init__(self, log):
        self.log = log

    def fit(self, X, y):
        self.log.append(("fit", hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(), tuple(y)))
        self.first = y[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.first)


def run_once(tmp_path, monkeypatch, test_seed: int):
    opened, coefs, fits = [], [], []
    monkeypatch.setattr(run_offline, "get_dataset", lambda name, **options: FakeDataset())
    monkeypatch.setattr(run_offline, "load_runs", lambda dataset, subject, cfg: sessions_with(test_seed))
    monkeypatch.setattr(run_offline, "make_decoder", lambda name, params, seed: SpyModel(fits))

    def fake_calibration(path, info):
        opened.append(str(path))
        return make_run(7, None).pick(info.ch_names)

    def recording_fit(calibration, derivations):
        coef = real_fit(calibration, derivations)
        coefs.append(coef)
        return coef

    real_fit = run_offline_eogreg.fit_eog_regression
    monkeypatch.setattr(run_offline_eogreg, "load_calibration_run", fake_calibration)
    monkeypatch.setattr(run_offline_eogreg, "fit_eog_regression", recording_fit)

    config = copy.deepcopy(CONFIG)
    config["dataset"] |= {"subjects": [1], "data_dir": str(tmp_path / "no-data")}
    config["windows"] |= {"lengths_s": [0.5, 2.0], "standard_s": 2.0}
    out = tmp_path / f"out{test_seed}"
    for key in ("output", "predictions", "check_output"):
        config["eog_regression"][key] = str(out / f"{key}.csv")
    path = tmp_path / f"config{test_seed}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_offline_eogreg.main(["--config", str(path), "--seed", "0"])
    return opened, coefs, fits, {key: pd.read_csv(out / f"{key}.csv") for key in ("output", "predictions",
                                                                                   "check_output")}


def test_only_the_session_t_calibration_file_is_opened(tmp_path, monkeypatch):
    opened, _, _, _ = run_once(tmp_path, monkeypatch, test_seed=100)
    assert [Path(p).name for p in opened] == ["A01T.mat"]


def test_coefficients_and_fits_do_not_depend_on_session_e(tmp_path, monkeypatch):
    _, coefs_a, fits_a, _ = run_once(tmp_path, monkeypatch, test_seed=100)
    _, coefs_b, fits_b, _ = run_once(tmp_path, monkeypatch, test_seed=500)
    np.testing.assert_array_equal(coefs_a[0], coefs_b[0])
    assert fits_a == fits_b and len(fits_a) == 2 * len(CONFIG["decoders"])


def test_all_outputs_written_with_provenance(tmp_path, monkeypatch):
    _, _, _, outputs = run_once(tmp_path, monkeypatch, test_seed=100)
    assert len(outputs["output"]) == 2 * len(CONFIG["decoders"])
    assert len(outputs["predictions"]) == 2 * len(CONFIG["decoders"]) * 16  # 16 test trials
    assert set(outputs["check_output"]["band"]) == {"recorded", "decoding"}
    for table in outputs.values():
        assert {"seed", "config", "git_commit", "git_dirty", "subject"} <= set(table.columns)


def test_config_cannot_point_the_calibration_at_session_e(tmp_path, monkeypatch):
    monkeypatch.setattr(run_offline, "get_dataset", lambda name, **options: FakeDataset())
    monkeypatch.setattr(run_offline, "load_runs", lambda dataset, subject, cfg: sessions_with(100))
    config = copy.deepcopy(CONFIG)
    config["dataset"] |= {"subjects": [1], "data_dir": str(tmp_path / "no-data")}
    config["eog_regression"]["calibration_files"] = {TEST: "A{subject:02d}E.mat"}
    for key in ("output", "predictions", "check_output"):
        config["eog_regression"][key] = str(tmp_path / f"{key}.csv")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="test-only"):
        run_offline_eogreg.main(["--config", str(path), "--seed", "0"])
