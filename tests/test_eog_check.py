"""EOG-confound check script: refuses test sessions, settings, and a positive control on synthetic runs."""

import copy

import mne
import numpy as np
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import eog_check
from mi_latency.scripts.eog_check import decoder_params, subject_rows

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
N_EEG, N_EOG = 4, 3


def test_refuses_test_session(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded although a test session was requested")

    monkeypatch.setattr(eog_check, "load_runs", refuse)
    config = copy.deepcopy(CONFIG)
    config["eog_check"]["sessions"] = ["0train", "1test"]
    config["eog_check"]["output"] = str(tmp_path / "out.csv")
    config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="test-only"):
        eog_check.main(["--config", str(path), "--seed", "0"])


def test_config_checks_training_session_only():
    assert CONFIG["eog_check"]["sessions"] == CONFIG["dataset"]["train_sessions"]


def test_decoder_params_override_only_eog():
    eeg, eog = decoder_params(CONFIG, "eeg"), decoder_params(CONFIG, "eog")
    assert eeg == CONFIG["decoders"]
    assert eog["csp_lda"]["n_components"] == 3
    assert {k: v for k, v in eog["csp_lda"].items() if k != "n_components"} == {
        k: v for k, v in CONFIG["decoders"]["csp_lda"].items() if k != "n_components"}
    assert eog["tangent_space"] == CONFIG["decoders"]["tangent_space"]


def make_run(seed: int, codes: list[int], eog_gain: float) -> mne.io.RawArray:
    """Noise EEG and EOG; during each trial's imagery period the EOG channel (class index mod 3) is scaled by
    `eog_gain`, so with a gain > 1 the class is readable from the eyes only (a planted confound)."""
    rng = np.random.default_rng(seed)
    spacing_s, first_s = 8.0, 1.0
    onsets = (first_s + spacing_s * np.arange(len(codes))) * SFREQ
    n_times = int(onsets[-1] + spacing_s * SFREQ)
    eeg = rng.standard_normal((N_EEG, n_times))
    eog = rng.standard_normal((N_EOG, n_times))
    stim = np.zeros(n_times)
    for onset, code in zip(onsets.astype(int), codes):
        stim[onset] = code
        start, stop = onset + int(2.0 * SFREQ), onset + int(6.0 * SFREQ)
        eog[(code - 1) % N_EOG, start:stop] *= eog_gain if code < 4 else 1.0
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + [f"EOG{i}" for i in range(N_EOG)] + ["STI"], SFREQ,
                           ch_types=["eeg"] * N_EEG + ["eog"] * N_EOG + ["stim"])
    return mne.io.RawArray(np.vstack([eeg, eog, stim]), info, verbose=False)


def runs_with(eog_gain: float) -> list[mne.io.RawArray]:
    codes = [1, 2, 3, 4] * 6  # 24 trials per run
    return [make_run(seed, codes[seed:] + codes[:seed], eog_gain) for seed in range(3)]


@pytest.fixture(scope="module")
def short_config():
    config = copy.deepcopy(CONFIG)
    config["windows"] |= {"lengths_s": [1.0, 2.0], "standard_s": 2.0}
    return config


@pytest.fixture(scope="module")
def planted(short_config):
    return subject_rows(runs_with(eog_gain=2.0), EVENT_ID, short_config, seed=0)


def test_rows_cover_every_window_source_and_decoder(planted, short_config):
    keys = {(r["window_s"], r["source"], r["decoder"]) for r in planted}
    assert keys == {(w, s, d) for w in short_config["windows"]["lengths_s"] for s in short_config["eog_check"]["sources"]
                    for d in short_config["decoders"]}
    for row in planted:
        assert row["n_trials"] == 72 and row["n_runs"] == 3
        assert row["n_channels"] == (N_EEG if row["source"] == "eeg" else N_EOG)


def test_planted_eog_confound_is_detected(planted):
    """Positive control: when only the eye channels carry the class, EOG-only decoding is above chance."""
    eog_rows = [r for r in planted if r["source"] == "eog_decoding_band"]
    assert all(r["above_chance"] for r in eog_rows)
    # Noise EEG may cross the uncorrected alpha = 0.05 threshold now and then, but stays far below the EOG rows.
    eeg_accuracy = [r["accuracy"] for r in planted if r["source"] == "eeg"]
    assert max(eeg_accuracy) < min(r["accuracy"] for r in eog_rows) - 0.3


def test_no_confound_stays_near_chance(short_config):
    rows = subject_rows(runs_with(eog_gain=1.0), EVENT_ID, short_config, seed=0)
    assert np.mean([r["above_chance"] for r in rows]) <= 0.25
