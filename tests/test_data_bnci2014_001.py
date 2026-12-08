"""Checks on the real BCI IV 2a files. Skipped until downloaded:

    uv run python -m mi_latency.scripts.download_data --config configs/sanity_2a.yaml

Expected values come from the dataset description desc_2a.pdf (Brunner et al. 2008, bbci.de/competition/iv).
"""

import hashlib

import mne
import numpy as np
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import DatasetConfig, get_dataset, load_subject, split_sessions, trial_counts

CONFIG = DatasetConfig.from_dict(load_config(REPO_ROOT / "configs" / "sanity_2a.yaml")["dataset"])
SUBJECT = 1
TRIALS_PER_CLASS_PER_SESSION = 72  # 6 runs x 48 trials, 12 per class per run
RUNS_PER_SESSION = 6
N_EEG, N_EOG, SFREQ = 22, 3, 250.0


def _downloaded(subject: int) -> bool:
    return all(any(CONFIG.data_dir.glob(f"**/A{subject:02d}{s}.mat")) for s in "TE")


pytestmark = pytest.mark.skipif(not _downloaded(SUBJECT), reason="BNCI2014_001 not downloaded")


def fingerprint(raw: mne.io.BaseRaw) -> str:
    return hashlib.sha256(raw.get_data().tobytes()).hexdigest()


@pytest.fixture(scope="module")
def dataset():
    return get_dataset(CONFIG.name)


@pytest.fixture(scope="module")
def sessions(dataset):
    return load_subject(dataset, SUBJECT, CONFIG.data_dir)


def test_session_names_match_config(sessions):
    """Session names changed between MOABB versions."""
    assert set(sessions) == set(CONFIG.train_sessions) | set(CONFIG.test_sessions)


def test_each_session_has_six_runs_and_balanced_trials(sessions, dataset):
    for runs in sessions.values():
        assert len(runs) == RUNS_PER_SESSION
        assert trial_counts(runs, dataset.event_id) == {
            name: TRIALS_PER_CLASS_PER_SESSION for name in dataset.event_id
        }


def test_channels_and_sampling_rate(sessions):
    for runs in sessions.values():
        for raw in runs:
            assert raw.info["sfreq"] == SFREQ
            assert len(mne.pick_types(raw.info, eeg=True)) == N_EEG
            assert len(mne.pick_types(raw.info, eog=True)) == N_EOG


def test_no_test_session_run_in_train(sessions):
    split = split_sessions(sessions, CONFIG.train_sessions, CONFIG.test_sessions)
    train = {fingerprint(raw) for raw in split.train}
    test = {fingerprint(raw) for raw in split.test}
    assert train and test
    assert not train & test
    assert train == {fingerprint(raw) for name in CONFIG.train_sessions for raw in sessions[name]}
    assert test == {fingerprint(raw) for name in CONFIG.test_sessions for raw in sessions[name]}


CHECKSUMS = REPO_ROOT / "configs" / "checksums" / "BNCI2014_001.sha256"


def test_files_match_recorded_checksums():
    """The downloaded files are the ones recorded on first download (MOABB 1.7.2 fetches them via NEMAR)."""
    expected = dict(line.split()[::-1] for line in CHECKSUMS.read_text(encoding="utf-8").splitlines() if line)
    found = {path.name: path for path in CONFIG.data_dir.glob("MNE-bnci-data/**/A0*.mat")}
    assert set(found) == set(expected)
    for name, path in found.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[name], name


def test_preprocessed_runs_are_finite_and_keep_events(sessions):
    """Causal band-pass on a real training run: no NaN gaps (they would poison the recursive filter)."""
    from mi_latency.preprocessing import preprocess_raw

    pre = load_config(REPO_ROOT / "configs" / "sanity_2a.yaml")["preprocessing"]
    raw = sessions[CONFIG.train_sessions[0]][0]
    out = preprocess_raw(raw, *pre["band_hz"], pre["filter_order"])
    assert len(mne.pick_types(out.info, eeg=True)) == N_EEG
    assert len(mne.pick_types(out.info, eog=True)) == 0
    assert np.all(np.isfinite(out.get_data()))
    np.testing.assert_array_equal(mne.find_events(out, shortest_event=1), mne.find_events(raw, shortest_event=1))


# --- per-window epoching and artifact flags (training session only) ---

CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DATASET_FACTS = REPO_ROOT / "results" / "sanity_2a" / "dataset_facts.csv"


@pytest.fixture(scope="module")
def annotated_train_runs():
    """Session T of every subject, with the expert artifact marks as annotations."""
    dataset = get_dataset(CONFIG.name, artifact_handling="annotate")
    return dataset, {subject: load_subject(dataset, subject, CONFIG.data_dir)[CONFIG.train_sessions[0]]
                     for subject in CONFIG.subjects}


def classical_windows(dataset, runs, length_s):
    from mi_latency.data import WindowConfig, extract_windows

    windows = WindowConfig.from_dict(CLASSICAL["windows"])
    return extract_windows(runs, dataset.event_id, windows.start_s(CONFIG.cue_s), length_s,
                           (CONFIG.cue_s, CONFIG.imagery_end_s), CLASSICAL["artifacts"]["annotation"])


@pytest.mark.parametrize("length_s", CLASSICAL["windows"]["lengths_s"])
def test_preprocessed_windows_keep_all_trials(annotated_train_runs, length_s):
    """Every window of the grid fits inside its run for all 288 trials, after the causal band-pass."""
    from mi_latency.preprocessing import preprocess_raw

    dataset, runs = annotated_train_runs
    pre = CLASSICAL["preprocessing"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs[SUBJECT]]
    trials = classical_windows(dataset, filtered, length_s)
    assert trials.X.shape == (288, N_EEG, round(length_s * SFREQ))
    assert np.all(np.isfinite(trials.X))
    assert {name: int(np.sum(trials.y == name)) for name in dataset.event_id} == {
        name: TRIALS_PER_CLASS_PER_SESSION for name in dataset.event_id}
    assert sorted(set(trials.run)) == list(range(RUNS_PER_SESSION))


def test_artifact_flags_match_dataset_facts(annotated_train_runs):
    """Flag counts per subject equal the expert marks counted in the sanity checks."""
    import pandas as pd

    facts = pd.read_csv(DATASET_FACTS)
    facts = facts[facts.session == CONFIG.train_sessions[0]].set_index("subject")["n_artifact_trials"]
    dataset, runs = annotated_train_runs
    shortest = min(CLASSICAL["windows"]["lengths_s"])
    flags = {subject: int(classical_windows(dataset, subject_runs, shortest).artifact.sum())
             for subject, subject_runs in runs.items()}
    assert flags == facts.to_dict()
