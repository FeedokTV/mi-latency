"""Tests for the session-T deep pilot script."""

import copy

import mne
import numpy as np
import pandas as pd
import pytest
import yaml
from skorch.callbacks import EarlyStopping

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import pilot_deep
from mi_latency.scripts.pilot_deep import check_windows_in_grid, subject_pilot

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
N_EEG, N_RUNS = 4, 3
CODES = [1, 2, 3, 4, 1, 2, 3, 4]
FAST = {"max_epochs": 3, "batch_size": 4}  # small synthetic runs: 16 training trials
EARLY_STOPPING_THRESHOLD = EarlyStopping().threshold  # skorch's default relative threshold (1e-4)


def make_run(seed: int) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    onsets = ((1.0 + 8.0 * np.arange(len(CODES))) * SFREQ).astype(int)
    n_times = onsets[-1] + int(8.0 * SFREQ)
    stim = np.zeros(n_times)
    stim[onsets] = CODES
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["STI"], SFREQ, ch_types=["eeg"] * N_EEG + ["stim"])
    return mne.io.RawArray(np.vstack([rng.standard_normal((N_EEG, n_times)) * 1e-5, stim]), info, verbose=False)


def fast_config(tmp_path=None) -> dict:
    config = copy.deepcopy(CONFIG)
    for params in config["decoders"].values():
        params.update(FAST)
    if tmp_path is not None:
        config["pilot"]["summary_output"] = str(tmp_path / "summary.csv")
        config["pilot"]["history_output"] = str(tmp_path / "history.csv")
        config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    return config


def write_config(config: dict, tmp_path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def test_config_pilot_uses_training_session_and_grid_windows():
    assert CONFIG["pilot"]["sessions"] == CONFIG["dataset"]["train_sessions"]
    check_windows_in_grid(CONFIG["pilot"]["windows_s"], CONFIG)


@pytest.mark.parametrize("windows", [[], [0.25], [0.5, 4.0]])
def test_off_grid_windows_are_refused(windows):
    with pytest.raises(ValueError, match="subset of the grid"):
        check_windows_in_grid(windows, CONFIG)


def test_refuses_test_session(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded although a test session was requested")

    monkeypatch.setattr(pilot_deep, "load_runs", refuse)
    config = fast_config(tmp_path)
    config["pilot"]["sessions"] = ["0train", "1test"]
    with pytest.raises(ValueError, match="test-only"):
        pilot_deep.main(["--config", write_config(config, tmp_path), "--seed", "0"])


def test_subject_pilot_rows():
    config = fast_config()
    summary, history = subject_pilot([make_run(i) for i in range(N_RUNS)], EVENT_ID, config, seed=0)
    n_fits = len(config["pilot"]["windows_s"]) * len(config["decoders"])
    assert len(summary) == n_fits
    for row in summary:
        assert (row["n_train"], row["n_valid"]) == (2 * len(CODES), len(CODES))  # last run validates
        assert 1 <= row["best_epoch"] <= row["n_epochs"] <= row["max_epochs"] == FAST["max_epochs"]
        assert row["fit_s"] > 0
        epochs = [h for h in history if (h["decoder"], h["window_s"]) == (row["decoder"], row["window_s"])]
        assert [h["epoch"] for h in epochs] == list(range(1, row["n_epochs"] + 1))
        # EarlyStopping counts a new best only below best x (1 - threshold) (skorch default), so the kept
        # loss is the minimum or within that relative threshold above it.
        lowest = min(h["valid_loss"] for h in epochs)
        assert lowest <= row["best_valid_loss"] <= lowest / (1 - EARLY_STOPPING_THRESHOLD)
    for name, params in config["decoders"].items():
        lrs = [h["lr"] for h in history if h["decoder"] == name]
        assert lrs[0] == params["optimizer_params"]["lr"]  # the optimizer's lr is logged, with or without scheduler
    assert len({h["lr"] for h in history if h["decoder"] == "eegnet"}) == 1  # no scheduler: constant


def test_main_never_touches_session_e_and_writes_outputs(tmp_path, monkeypatch):
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"session E was touched ({name})")

    class FakeDataset:
        event_id = EVENT_ID

    sessions = {"0train": [make_run(i) for i in range(N_RUNS)], "1test": [Untouchable(), Untouchable()]}
    monkeypatch.setattr(pilot_deep, "get_dataset", lambda name, **options: FakeDataset())
    monkeypatch.setattr(pilot_deep, "load_runs", lambda dataset, subject, cfg: sessions)
    config = fast_config(tmp_path)
    pilot_deep.main(["--config", write_config(config, tmp_path), "--seed", "0"])

    summary = pd.read_csv(tmp_path / "summary.csv")
    history = pd.read_csv(tmp_path / "history.csv")
    assert len(summary) == len(config["pilot"]["subjects"]) * len(config["pilot"]["windows_s"]) * 2
    assert len(history) == summary["n_epochs"].sum()
    for table in (summary, history):
        assert {"seed", "git_commit", "git_dirty", "pkg_torch", "pkg_braindecode"} <= set(table.columns)
    assert {"cpu_model", "on_ac_power"} <= set(summary.columns)
