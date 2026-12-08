"""Checks on the real BCI IV 2b files. Skipped until downloaded:

    uv run python -m mi_latency.scripts.download_data --config configs/classical_2b.yaml --seed 0

Expected values come from the dataset description desc_2b.pdf (Leeb et al. 2008, bbci.de/competition/iv) and
from the files themselves: subject 1 has 120 / 120 / 160 / 160 / 160 trials in its
five sessions; the screening sessions of some other subjects hold 140 or 160 trials.
"""

import hashlib

import mne
import numpy as np
import pytest
from scipy.io import loadmat

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import ARTIFACT_LABEL, DatasetConfig, class_events, get_dataset, load_runs, load_subject

CONFIG = DatasetConfig.from_dict(load_config(REPO_ROOT / "configs" / "classical_2b.yaml")["dataset"])
SUBJECT = 1
TRIALS_PER_SESSION = {"0train": 120, "1train": 120, "2train": 160, "3test": 160, "4test": 160}  # subject 1
RUNS_PER_SESSION = {"0train": 1, "1train": 1, "2train": 4, "3test": 4, "4test": 4}  # screening sessions uncut
N_EEG, N_EOG, SFREQ = 3, 3, 250.0
CHECKSUMS = REPO_ROOT / "configs" / "checksums" / "BNCI2014_004.sha256"


def _downloaded(subject: int) -> bool:
    return all(any(CONFIG.data_dir.glob(f"**/B{subject:02d}{s}.mat")) for s in "TE")


pytestmark = pytest.mark.skipif(not _downloaded(SUBJECT), reason="BNCI2014_004 not downloaded")


@pytest.fixture(scope="module")
def dataset():
    return get_dataset(CONFIG.name, **CONFIG.dataset_options)


@pytest.fixture(scope="module")
def sessions(dataset):
    return load_runs(dataset, SUBJECT, CONFIG)


def test_session_names_match_config(sessions):
    assert set(sessions) == set(CONFIG.train_sessions) | set(CONFIG.test_sessions)


def test_two_classes_three_bipolar_channels_and_three_eog(dataset, sessions):
    assert set(dataset.event_id) == {"left_hand", "right_hand"}
    for runs in sessions.values():
        for raw in runs:
            assert raw.info["sfreq"] == SFREQ
            assert len(mne.pick_types(raw.info, eeg=True)) == N_EEG
            assert len(mne.pick_types(raw.info, eog=True)) == N_EOG
            assert np.all(np.isfinite(raw.get_data()))


def test_runs_and_trials_per_session(dataset, sessions):
    for name, runs in sessions.items():
        assert len(runs) == RUNS_PER_SESSION[name], name
        counts = [len(class_events(raw, dataset.event_id)) for raw in runs]
        assert sum(counts) == TRIALS_PER_SESSION[name], name
        if len(runs) > 1:
            assert set(counts) == {CONFIG.trials_per_run[name]}


def test_artifact_marks_equal_the_mat_flags(dataset, sessions):
    """Every expert-marked trial of the .mat structs becomes one annotation on the session's runs."""
    for name, (file, index) in CONFIG.mat_artifacts.items():
        path = next(CONFIG.data_dir.glob(f"**/{file.format(subject=SUBJECT)}"))
        struct = np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"])[index]
        marked = sum(int(np.sum(raw.annotations.description == ARTIFACT_LABEL)) for raw in sessions[name])
        assert marked == int(np.sum(struct.artifacts)) > 0, name


def test_cutting_keeps_the_events_of_the_uncut_session(dataset):
    whole = load_subject(dataset, SUBJECT, CONFIG.data_dir)
    cut = load_runs(dataset, SUBJECT, CONFIG)
    for name in CONFIG.trials_per_run:
        before = class_events(whole[name][0], dataset.event_id)[:, 0]
        after = np.concatenate([class_events(raw, dataset.event_id)[:, 0] for raw in cut[name]])
        np.testing.assert_array_equal(after, before)


def test_files_match_recorded_checksums():
    expected = dict(line.split()[::-1] for line in CHECKSUMS.read_text(encoding="utf-8").splitlines() if line)
    expected = {name.lstrip("*"): digest for name, digest in expected.items()}
    found = {path.name: path for path in CONFIG.data_dir.glob("MNE-bnci-data/**/B0*.mat")}
    assert set(found) == set(expected)
    for name, path in found.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[name], name
