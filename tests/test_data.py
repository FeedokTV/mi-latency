"""Unit tests for data.py on synthetic recordings (no download needed)."""

import os

import mne
import numpy as np
import pytest
from moabb.datasets.base import BaseDataset

from mi_latency import data
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import DatasetConfig, SessionSplit, data_dir_env, get_dataset, load_subject, split_sessions

SFREQ = 250.0
N_SAMPLES = 10


def make_raw(marker: float) -> mne.io.RawArray:
    """One-channel run whose samples all equal `marker`, so tests can tell runs apart."""
    info = mne.create_info(["C3"], SFREQ, ch_types="eeg")
    return mne.io.RawArray(np.full((1, N_SAMPLES), marker), info, verbose=False)


def markers(runs: list[mne.io.BaseRaw]) -> list[float]:
    return [float(raw.get_data()[0, 0]) for raw in runs]


@pytest.fixture
def two_sessions():
    return {"0train": [make_raw(1), make_raw(2)], "1test": [make_raw(3), make_raw(4)]}


# --- split_sessions ----------------------------------------------------------


def test_split_assigns_runs_by_session(two_sessions):
    split = split_sessions(two_sessions, ["0train"], ["1test"])
    assert isinstance(split, SessionSplit)
    assert markers(split.train) == [1, 2]
    assert markers(split.test) == [3, 4]


def test_split_several_sessions_per_side_keeps_config_order():
    sessions = {str(i): [make_raw(i)] for i in range(5)}  # like BCI IV 2b: 3 train + 2 test sessions
    split = split_sessions(sessions, ["2", "0", "1"], ["3", "4"])
    assert markers(split.train) == [2, 0, 1]
    assert markers(split.test) == [3, 4]


def test_split_train_and_test_share_no_run(two_sessions):
    split = split_sessions(two_sessions, ["0train"], ["1test"])
    assert not {id(r) for r in split.train} & {id(r) for r in split.test}


def test_split_rejects_overlap(two_sessions):
    with pytest.raises(ValueError, match="both train and test"):
        split_sessions(two_sessions, ["0train", "1test"], ["1test"])


def test_split_rejects_missing_session_and_lists_available(two_sessions):
    with pytest.raises(KeyError, match="available"):
        split_sessions(two_sessions, ["session_T"], ["1test"])


def test_split_rejects_unassigned_session():
    sessions = {"0train": [make_raw(1)], "1test": [make_raw(2)], "2extra": [make_raw(3)]}
    with pytest.raises(ValueError, match="neither"):
        split_sessions(sessions, ["0train"], ["1test"])


@pytest.mark.parametrize(("train", "test"), [([], ["1test"]), (["0train"], []), ([], [])])
def test_split_rejects_empty_side(two_sessions, train, test):
    with pytest.raises(ValueError, match="must be given"):
        split_sessions(two_sessions, train, test)


def test_split_rejects_duplicate_session(two_sessions):
    with pytest.raises(ValueError, match="twice"):
        split_sessions(two_sessions, ["0train", "0train"], ["1test"])


def test_split_session_without_runs():
    split = split_sessions({"a": [], "b": [make_raw(1)]}, ["a"], ["b"])
    assert split.train == []
    assert markers(split.test) == [1]


# --- get_dataset -------------------------------------------------------------


def test_get_dataset_by_name():
    dataset = get_dataset("BNCI2014_001")
    assert isinstance(dataset, BaseDataset)
    assert dataset.code == "BNCI2014-001"


def test_get_dataset_passes_options():
    assert get_dataset("BNCI2014_001", artifact_handling="annotate").artifact_handling == "annotate"


def test_get_dataset_unknown_option_fails():
    with pytest.raises(TypeError):
        get_dataset("BNCI2014_001", not_an_option=True)


def test_moabb_events_are_trial_starts_matching_config():
    """MOABB's imagery interval starts at the cue, `cue_s` after its event; fails if a MOABB update moves events."""
    cfg = DatasetConfig.from_dict(load_config(REPO_ROOT / "configs" / "sanity_2a.yaml")["dataset"])
    assert get_dataset(cfg.name).interval == [cfg.cue_s, cfg.imagery_end_s]


@pytest.mark.parametrize("name", ["NotADataset", "bnci", "BaseDataset_typo", ""])
def test_get_dataset_rejects_unknown(name):
    with pytest.raises(ValueError, match="not a MOABB dataset"):
        get_dataset(name)


# --- data_dir_env ------------------------------------------------------------


def test_data_dir_env_sets_and_removes(monkeypatch, tmp_path):
    monkeypatch.delenv("MNE_DATA", raising=False)
    with data_dir_env(tmp_path):
        assert os.environ["MNE_DATA"] == str(tmp_path)
    assert "MNE_DATA" not in os.environ


def test_data_dir_env_restores_previous_value(monkeypatch, tmp_path):
    monkeypatch.setenv("MNE_DATA", "previous")
    with data_dir_env(tmp_path):
        pass
    assert os.environ["MNE_DATA"] == "previous"


def test_data_dir_env_restores_after_error(monkeypatch, tmp_path):
    monkeypatch.setenv("MNE_DATA", "previous")
    with pytest.raises(RuntimeError), data_dir_env(tmp_path):
        raise RuntimeError
    assert os.environ["MNE_DATA"] == "previous"


# --- load_subject (stub dataset, no download) --------------------------------


class StubDataset:
    """Mimics MOABB's get_data() return shape: {subject: {session: {run: raw}}}."""

    def __init__(self, sessions):
        self.sessions = sessions
        self.seen_env = None

    def get_data(self, subjects):
        self.seen_env = os.environ.get("MNE_DATA")
        return {subjects[0]: self.sessions}


def test_load_subject_sorts_runs_numerically_and_uses_data_dir(tmp_path):
    runs = {"10": make_raw(10), "2": make_raw(2), "0": make_raw(0)}
    stub = StubDataset({"0train": runs})
    data_dir = tmp_path / "new" / "dir"
    sessions = load_subject(stub, subject=1, data_dir=data_dir)
    assert markers(sessions["0train"]) == [0, 2, 10]  # not "0", "10", "2"
    assert stub.seen_env == str(data_dir)
    assert data_dir.is_dir()


def test_load_split_uses_config(monkeypatch, tmp_path):
    stub = StubDataset({"T": {"0": make_raw(1)}, "E": {"0": make_raw(2)}})
    monkeypatch.setattr(data, "get_dataset", lambda name: stub)
    cfg = DatasetConfig(name="X", subjects=[1], train_sessions=["T"], test_sessions=["E"], data_dir=tmp_path,
                        cue_s=2.0, imagery_end_s=6.0)
    split = data.load_split(cfg, subject=1)
    assert markers(split.train) == [1]
    assert markers(split.test) == [2]


# --- DatasetConfig -----------------------------------------------------------


def test_dataset_config_from_dict_resolves_data_dir():
    cfg = DatasetConfig.from_dict(
        {"name": "X", "subjects": [1], "train_sessions": ["a"], "test_sessions": ["b"], "data_dir": "data",
         "cue_s": 2, "imagery_end_s": 6}
    )
    assert cfg.data_dir == REPO_ROOT / "data"
    assert (cfg.cue_s, cfg.imagery_end_s) == (2.0, 6.0)


def test_dataset_config_missing_key():
    with pytest.raises(KeyError):
        DatasetConfig.from_dict({"name": "X"})


def test_sanity_config_is_valid():
    cfg = DatasetConfig.from_dict(load_config(REPO_ROOT / "configs" / "sanity_2a.yaml")["dataset"])
    assert cfg.name == "BNCI2014_001"
    assert cfg.subjects == list(range(1, 10))
    assert not set(cfg.train_sessions) & set(cfg.test_sessions)


# --- trial_counts ------------------------------------------------------------


def make_raw_with_events(codes: list[int]) -> mne.io.RawArray:
    """EEG + stim channel with one event per code, spaced apart."""
    spacing = 5
    stim = np.zeros(spacing * (len(codes) + 1))
    for i, code in enumerate(codes):
        stim[spacing * (i + 1)] = code
    eeg = np.zeros_like(stim)
    info = mne.create_info(["C3", "STI"], SFREQ, ch_types=["eeg", "stim"])
    return mne.io.RawArray(np.vstack([eeg, stim]), info, verbose=False)


EVENT_ID = {"left_hand": 1, "right_hand": 2}


def test_trial_counts_over_runs():
    runs = [make_raw_with_events([1, 2, 1]), make_raw_with_events([2])]
    assert data.trial_counts(runs, EVENT_ID) == {"left_hand": 2, "right_hand": 2}


def test_trial_counts_ignores_unknown_codes():
    assert data.trial_counts([make_raw_with_events([1, 7, 9])], EVENT_ID) == {"left_hand": 1}


def test_trial_counts_empty():
    assert data.trial_counts([], EVENT_ID) == {}
    assert data.trial_counts([make_raw_with_events([])], EVENT_ID) == {}


# --- epoch_runs --------------------------------------------------------------


def test_epoch_runs_concatenates_matching_events_only():
    runs = [make_raw_with_events([1, 2]), make_raw_with_events([7]), make_raw_with_events([2])]
    epochs = data.epoch_runs(runs, EVENT_ID, tmin=0.0, tmax=0.004)
    assert len(epochs) == 3
    assert sorted(epochs.events[:, 2]) == [1, 2, 2]
    assert epochs.ch_names == ["C3"]


def test_epoch_runs_times_relative_to_event():
    epochs = data.epoch_runs([make_raw_with_events([1])], EVENT_ID, tmin=-0.004, tmax=0.008)
    assert epochs.times[0] == pytest.approx(-0.004)
    assert epochs.times[-1] == pytest.approx(0.008)


def test_epoch_runs_without_events_raises():
    with pytest.raises(ValueError, match="no events"):
        data.epoch_runs([make_raw_with_events([7])], EVENT_ID, tmin=0.0, tmax=0.004)


# --- require_train_sessions --------------------------------------------------


@pytest.fixture
def cfg_2a(tmp_path):
    return DatasetConfig(name="X", subjects=[1], train_sessions=["0train"], test_sessions=["1test"], data_dir=tmp_path,
                         cue_s=2.0, imagery_end_s=6.0)


def test_require_train_sessions_accepts_train(cfg_2a):
    data.require_train_sessions(["0train"], cfg_2a)
    data.require_train_sessions([], cfg_2a)


@pytest.mark.parametrize("sessions", [["1test"], ["0train", "1test"]])
def test_require_train_sessions_rejects_test(cfg_2a, sessions):
    with pytest.raises(ValueError, match="test-only"):
        data.require_train_sessions(sessions, cfg_2a)


def test_require_train_sessions_rejects_unknown(cfg_2a):
    with pytest.raises(ValueError, match="not in the training set"):
        data.require_train_sessions(["session_T"], cfg_2a)


# --- event_times_s -----------------------------------------------------------


def test_event_times_s_class_events_only():
    raw = make_raw_with_events([1, 7, 2])  # events at samples 5, 10, 15
    np.testing.assert_allclose(data.event_times_s(raw, EVENT_ID), [5 / SFREQ, 15 / SFREQ])


def test_event_times_s_relative_to_run_start_after_crop():
    raw = make_raw_with_events([1, 2, 1]).crop(tmin=8 / SFREQ)  # first_samp = 8; events left at 10, 15
    np.testing.assert_allclose(data.event_times_s(raw, EVENT_ID), [2 / SFREQ, 7 / SFREQ])


def test_event_times_s_no_events():
    assert data.event_times_s(make_raw_with_events([7]), EVENT_ID).size == 0
