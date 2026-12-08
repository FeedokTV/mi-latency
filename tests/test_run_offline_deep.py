"""Tests for the deep offline run through run_offline and run_offline_eogreg."""

import copy

import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import run_offline, run_offline_eogreg
from mi_latency.scripts.run_offline import seeded_outputs, training_summary

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
TRAIN, TEST = CONFIG["dataset"]["train_sessions"][0], CONFIG["dataset"]["test_sessions"][0]
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
CODES = [1, 2, 3, 4, 4, 3, 2, 1]
FAST = {"max_epochs": 2, "batch_size": 4}


def make_run(seed: int, codes: list[int]) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    n_times = int((1 + 8 * len(codes)) * SFREQ)
    stim = np.zeros(n_times)
    stim[(np.arange(len(codes)) * 8 + 1) * int(SFREQ)] = codes
    info = mne.create_info([f"EEG{i}" for i in range(4)] + ["STI"], SFREQ, ["eeg"] * 4 + ["stim"])
    return mne.io.RawArray(np.vstack([rng.standard_normal((4, n_times)) * 1e-5, stim]), info, verbose=False)


class FakeDataset:
    event_id = EVENT_ID


def fast_config(tmp_path) -> dict:
    config = copy.deepcopy(CONFIG)
    config["dataset"]["subjects"] = [1]
    config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    config["offline"]["output"] = str(tmp_path / "scores_seed{seed}.csv")
    config["offline"]["predictions"] = str(tmp_path / "predictions_seed{seed}.csv")
    for params in config["decoders"].values():
        params.update(FAST)
    return config


def run_main(config: dict, tmp_path, seed: int, monkeypatch, loaded: list | None = None) -> None:
    sessions = {TRAIN: [make_run(1, CODES), make_run(2, CODES[::-1])],
                TEST: [make_run(3, CODES[2:] + CODES[:2]), make_run(4, CODES)]}

    def load(dataset, subject, cfg):
        if loaded is not None:
            loaded.append(subject)
        return sessions

    monkeypatch.setattr(run_offline, "get_dataset", lambda name, **options: FakeDataset())
    monkeypatch.setattr(run_offline, "load_runs", load)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_offline.main(["--config", str(path), "--seed", str(seed)])


def test_config_seeds_and_seeded_paths():
    assert CONFIG["offline"]["seeds"] == [0, 1, 2]
    assert CONFIG["eog_regression"]["seeds"] == [0]
    for section in (CONFIG["offline"], CONFIG["eog_regression"]):
        assert all("{seed}" in section[key] for key in ("output", "predictions"))


def test_seeded_outputs_format_and_refuse():
    settings = {"seeds": [0, 1], "output": "a_{seed}.csv", "predictions": "b_{seed}.csv"}
    assert seeded_outputs(settings, 1) == ("a_1.csv", "b_1.csv")
    with pytest.raises(ValueError, match="not in this run's seeds"):
        seeded_outputs(settings, 2)
    classical_offline = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")["offline"]  # no seed list, no placeholder
    assert seeded_outputs(classical_offline, 7) == (classical_offline["output"], classical_offline["predictions"])


def test_training_summary_only_for_models_that_report_it():
    class Plain:
        pass

    class Reporting:
        def training_summary(self):
            return {"best_epoch": 3}

    assert training_summary(Plain()) == {}
    assert training_summary(Reporting()) == {"best_epoch": 3}


def test_seed_outside_the_list_is_refused_before_loading(tmp_path, monkeypatch):
    loaded = []
    with pytest.raises(ValueError, match="not in this run's seeds"):
        run_main(fast_config(tmp_path), tmp_path, seed=5, monkeypatch=monkeypatch, loaded=loaded)
    assert loaded == []


def test_eogreg_refuses_a_seed_outside_its_list(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded")

    monkeypatch.setattr(run_offline, "load_runs", refuse)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(fast_config(tmp_path)), encoding="utf-8")
    with pytest.raises(ValueError, match="not in this run's seeds"):
        run_offline_eogreg.main(["--config", str(path), "--seed", "1"])


def test_deep_main_run_writes_per_seed_tables_with_training_columns(tmp_path, monkeypatch):
    config = fast_config(tmp_path)
    run_main(config, tmp_path, seed=1, monkeypatch=monkeypatch)
    scores = pd.read_csv(tmp_path / "scores_seed1.csv")
    predictions = pd.read_csv(tmp_path / "predictions_seed1.csv")
    n_rows = len(config["windows"]["lengths_s"]) * len(config["decoders"])
    assert len(scores) == n_rows
    assert set(scores["decoder"]) == set(config["decoders"])
    assert (scores["n_fit"] == len(CODES)).all() and (scores["n_valid"] == len(CODES)).all()
    assert (scores["n_fit"] + scores["n_valid"] == scores["n_train"]).all()
    assert ((1 <= scores["best_epoch"]) & (scores["best_epoch"] <= scores["n_epochs"])
            & (scores["n_epochs"] <= scores["max_epochs"])).all()
    assert (scores["n_threads"] == config["decoders"]["eegnet"]["n_threads"]).all()
    assert (scores["seed"] == 1).all()
    assert {"git_commit", "git_dirty", "pkg_torch", "pkg_braindecode", "pkg_skorch"} <= set(scores.columns)
    assert len(predictions) == n_rows * 2 * len(CODES)  # every test trial of both test runs, per row
