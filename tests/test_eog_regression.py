"""EOG regression: calibration-run loading, coefficient fit, causal application; real-data tests skip without files."""

import mne
import numpy as np
import pytest
from mne.preprocessing import EOGRegression
from scipy.io import savemat

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import (MICROVOLT, DatasetConfig, calibration_file, get_dataset, load_calibration_run,
                             load_subject)
from mi_latency.preprocessing import (apply_eog_regression, bipolar_eog, design_bandpass, filter_continuous,
                                      fit_eog_regression)

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DERIVATIONS = CONFIG["eog_regression"]["bipolar_eog"]
SFREQ = 250.0
N_EEG, N_TIMES = 4, 5000
TRUE_COEF = np.array([[0.5, 0.1], [0.2, -0.3], [0.0, 0.4], [-0.1, 0.05]])


def make_raw(seed: int, coef: np.ndarray = TRUE_COEF, with_stim: bool = True) -> mne.io.RawArray:
    """EEG = independent 'brain' noise + coef @ bipolar EOG. Returns the raw; the brain part is in `raw.brain`."""
    rng = np.random.default_rng(seed)
    eog = np.cumsum(rng.standard_normal((3, N_TIMES)), axis=1) * 1e-6  # slow, large eye signals
    brain = rng.standard_normal((N_EEG, N_TIMES)) * 1e-6
    bipolar = np.vstack([eog[0] - eog[1], eog[2] - eog[1]])
    data = [brain + coef @ bipolar, eog]
    names = [f"EEG{i}" for i in range(N_EEG)] + ["EOG1", "EOG2", "EOG3"]
    types = ["eeg"] * N_EEG + ["eog"] * 3
    if with_stim:
        data.append(np.zeros((1, N_TIMES)))
        names, types = names + ["STI"], types + ["stim"]
    raw = mne.io.RawArray(np.vstack(data), mne.create_info(names, SFREQ, types), verbose=False)
    raw.brain = brain
    return raw


# --- fit / apply ---------------------------------------------------------------------------------------------


def test_bipolar_eog_derivations():
    raw = make_raw(0)
    eog = raw.get_data(picks="eog")
    np.testing.assert_allclose(bipolar_eog(raw, DERIVATIONS), [eog[0] - eog[1], eog[2] - eog[1]])


def test_fit_recovers_propagation_coefficients():
    coef = fit_eog_regression(make_raw(0, with_stim=False), DERIVATIONS)
    np.testing.assert_allclose(coef, TRUE_COEF, atol=0.01)


def mne_model(raw, coef=None):
    """MNE's EOGRegression on `raw` with the bipolar channels added; `set_eeg_reference([])` declares the existing
    (here: synthetic, in the data: mastoid) reference, which MNE requires to be explicit."""
    with_bipolar = mne.set_bipolar_reference(raw, ["EOG1", "EOG3"], ["EOG2", "EOG2"], ch_name=list(DERIVATIONS),
                                             drop_refs=False, copy=True, verbose=False)
    with_bipolar.set_eeg_reference(ref_channels=[], verbose=False)
    model = EOGRegression(picks="eeg", picks_artifact=list(DERIVATIONS), proj=False).fit(with_bipolar)
    if coef is not None:
        model.coef_ = coef
    return model, with_bipolar


def test_fit_matches_mne_eog_regression():
    calibration = make_raw(0)
    np.testing.assert_allclose(fit_eog_regression(calibration, DERIVATIONS), mne_model(calibration)[0].coef_,
                               rtol=1e-10)


@pytest.mark.parametrize("broken", ["flat", "duplicate"])
def test_fit_rejects_rank_deficient_eog(broken):
    calibration = make_raw(0)
    if broken == "flat":
        calibration._data[N_EEG + 0] = calibration._data[N_EEG + 1]  # EOG1 == EOG2: first derivation is zero
    else:
        calibration._data[N_EEG + 2] = calibration._data[N_EEG + 0]  # EOG3 == EOG1: both derivations equal
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_eog_regression(calibration, DERIVATIONS)


def test_fit_ignores_constant_offsets():
    calibration = make_raw(0)
    shifted = make_raw(0)
    shifted._data[:-1] += 1e-4  # every EEG and EOG channel
    np.testing.assert_allclose(fit_eog_regression(shifted, DERIVATIONS), fit_eog_regression(calibration, DERIVATIONS))


def test_apply_removes_the_eog_part():
    calibration, task = make_raw(0), make_raw(1)
    corrected = apply_eog_regression(task, fit_eog_regression(calibration, DERIVATIONS), DERIVATIONS)
    residual = corrected.get_data(picks="eeg") - task.brain
    assert np.abs(residual).max() < 0.05 * np.abs(task.get_data(picks="eeg") - task.brain).max()


def test_apply_changes_eeg_only():
    task = make_raw(1)
    corrected = apply_eog_regression(task, TRUE_COEF, DERIVATIONS)
    np.testing.assert_array_equal(corrected.get_data(picks=["eog", "stim"]), task.get_data(picks=["eog", "stim"]))
    assert task.get_data(picks="eeg")[0, 0] != corrected.get_data(picks="eeg")[0, 0]  # input untouched below
    np.testing.assert_array_equal(task.get_data(picks="eeg"), make_raw(1).get_data(picks="eeg"))


def test_apply_is_causal():
    """Changing samples from k on leaves every output sample before k unchanged."""
    task, changed = make_raw(1), make_raw(1)
    cut = 3000
    changed._data[:, cut:] = np.random.default_rng(9).standard_normal(changed._data[:, cut:].shape) * 1e-5
    a = apply_eog_regression(task, TRUE_COEF, DERIVATIONS).get_data()
    b = apply_eog_regression(changed, TRUE_COEF, DERIVATIONS).get_data()
    np.testing.assert_array_equal(a[:, :cut], b[:, :cut])


def test_apply_matches_mne_after_the_band_pass():
    """MNE's apply also subtracts the EOG's run mean (non-causal); after the causal band-pass both are identical."""
    task = make_raw(1)
    ours = apply_eog_regression(task, TRUE_COEF, DERIVATIONS).get_data(picks="eeg")
    model, with_bipolar = mne_model(task, TRUE_COEF)
    theirs = model.apply(with_bipolar).get_data(picks="eeg")
    offset = theirs - ours
    np.testing.assert_allclose(offset, offset[:, :1] * np.ones_like(offset), atol=1e-18)  # a constant per channel
    sos = design_bandpass(8, 30, 4, SFREQ)
    np.testing.assert_allclose(filter_continuous(ours, sos), filter_continuous(theirs, sos), atol=1e-15)


def test_apply_rejects_wrong_coefficient_shape():
    with pytest.raises(ValueError, match="shape"):
        apply_eog_regression(make_raw(1), TRUE_COEF[:2], DERIVATIONS)


# --- calibration run loading -----------------------------------------------------------------------------------


def write_mat(path, runs):
    """A BNCI-like .mat file: a cell array of run structs with X (samples x channels, µV), trial and fs."""
    cells = np.empty(len(runs), dtype=object)
    for i, (X, trial) in enumerate(runs):
        cells[i] = {"X": X, "trial": np.array(trial, dtype=float), "fs": SFREQ, "y": np.array([]),
                    "classes": np.array([], dtype=object), "artifacts": np.array([])}
    savemat(path, {"data": cells})


def channel_info(n=N_EEG + 3):
    return mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["EOG1", "EOG2", "EOG3"][: n - N_EEG], SFREQ,
                           ["eeg"] * N_EEG + ["eog"] * (n - N_EEG))


def test_load_calibration_run_takes_the_last_run_without_trials_in_volts(tmp_path):
    runs = [(np.full((100, 7), 1.0), []), (np.full((120, 7), 2.0), []), (np.full((300, 7), 3.0), [10, 50])]
    write_mat(tmp_path / "A01T.mat", runs)
    raw = load_calibration_run(tmp_path / "A01T.mat", channel_info())
    assert raw.n_times == 120
    np.testing.assert_allclose(raw.get_data(), 2.0 * MICROVOLT)


def test_load_calibration_run_single_calibration_run(tmp_path):
    write_mat(tmp_path / "A04T.mat", [(np.full((80, 7), 5.0), []), (np.zeros((300, 7)), [10])])
    assert load_calibration_run(tmp_path / "A04T.mat", channel_info()).n_times == 80


def test_load_calibration_run_without_calibration_raises(tmp_path):
    write_mat(tmp_path / "A01T.mat", [(np.zeros((300, 7)), [10]), (np.zeros((300, 7)), [20])])
    with pytest.raises(ValueError, match="no run without trials"):
        load_calibration_run(tmp_path / "A01T.mat", channel_info())


def test_load_calibration_run_rejects_channel_mismatch(tmp_path):
    write_mat(tmp_path / "A01T.mat", [(np.zeros((100, 7)), [])])
    with pytest.raises(ValueError, match="channels"):
        load_calibration_run(tmp_path / "A01T.mat", channel_info(n=N_EEG + 2))


@pytest.fixture
def cfg(tmp_path):
    return DatasetConfig(name="X", subjects=[1], train_sessions=["0train"], test_sessions=["1test"], data_dir=tmp_path,
                         cue_s=2.0, imagery_end_s=6.0)


class FakeDataset:
    """Stands in for the MOABB dataset: `data_path` lists the files MOABB would load."""

    def __init__(self, paths):
        self.paths = paths

    def data_path(self, subject):
        return [p.format(subject=subject) for p in self.paths]


def test_calibration_file_is_the_training_file_moabb_loads(cfg, tmp_path):
    dataset = FakeDataset([str(tmp_path / "A{subject:02d}T.mat"), str(tmp_path / "A{subject:02d}E.mat")])
    files = CONFIG["eog_regression"]["calibration_files"]
    assert calibration_file(dataset, cfg, files, "0train", 3) == tmp_path / "A03T.mat"
    with pytest.raises(FileNotFoundError):
        calibration_file(FakeDataset([str(tmp_path / "A{subject:02d}E.mat")]), cfg, files, "0train", 3)


def test_calibration_file_refuses_the_test_session(cfg):
    with pytest.raises(ValueError, match="test-only"):
        calibration_file(FakeDataset(["A{subject:02d}E.mat"]), cfg, {"1test": "A{subject:02d}E.mat"}, "1test", 1)


def test_config_calibrates_on_training_sessions_only():
    assert set(CONFIG["eog_regression"]["calibration_files"]) <= set(CONFIG["dataset"]["train_sessions"])


# --- real data ---------------------------------------------------------------------------------------------------

DATASET = DatasetConfig.from_dict(CONFIG["dataset"])
real_data = pytest.mark.skipif(not any(DATASET.data_dir.glob("**/A01T.mat")), reason="BNCI2014_001 not downloaded")


@real_data
@pytest.mark.parametrize("subject", DATASET.subjects)
def test_calibration_run_is_the_eye_movement_block(subject):
    """The loaded run has the channels and units of MOABB's task runs, and much larger bipolar EOG activity than a
    task run (desc_2a.pdf: the last calibration block is one minute of eye movements)."""
    dataset = get_dataset(DATASET.name)
    task = load_subject(dataset, subject, DATASET.data_dir)[DATASET.train_sessions[0]][0]
    info = mne.pick_info(task.info, mne.pick_types(task.info, eeg=True, eog=True))
    path = calibration_file(dataset, DATASET, CONFIG["eog_regression"]["calibration_files"],
                            DATASET.train_sessions[0], subject)
    calibration = load_calibration_run(path, info)
    assert calibration.ch_names == info.ch_names
    assert 60 * SFREQ < calibration.n_times < 4 * 60 * SFREQ
    assert bipolar_eog(calibration, DERIVATIONS).std() > 2 * bipolar_eog(task, DERIVATIONS).std()
    eeg_ratio = calibration.get_data(picks="eeg").std() / task.get_data(picks="eeg").std()
    assert 0.1 < eeg_ratio < 10  # same units as MOABB (volts)


# --- correction check (run_offline_eogreg) ---------------------------------------------------------------------


def test_correlation_drops_after_correction():
    from mi_latency.scripts.run_offline_eogreg import correction_check_rows, eeg_eog_correlation

    runs = [make_raw(1), make_raw(2)]
    before = eeg_eog_correlation(runs, DERIVATIONS)
    assert before.shape == (N_EEG, 2) and np.abs(before).max() > 0.5

    def correct(raw):
        return apply_eog_regression(raw, TRUE_COEF, DERIVATIONS)

    rows = correction_check_rows(runs, correct, DERIVATIONS, CONFIG)
    assert len(rows) == N_EEG * 2 * 2  # channels x derivations x bands
    assert {r["band"] for r in rows} == {"recorded", "decoding"}
    for row in rows:
        assert abs(row["corr_after"]) < 0.1  # brain part is independent of the EOG in both bands
        if row["band"] == "recorded":
            assert abs(row["corr_before"]) > abs(row["corr_after"])
