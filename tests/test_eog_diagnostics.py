"""EOG diagnostics script: refuses test sessions; finds a planted cue-locked glance; pre-cue windows stay at chance."""

import copy

import mne
import numpy as np
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import eog_diagnostics
from mi_latency.scripts.eog_diagnostics import (BIPOLAR_SOURCE, bipolar_means, derivation_index,
                                                subject_diagnostics)

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
# Planted glance towards the arrow and back, in µV on (EOG1, EOG2, EOG3): left/right move EOG1 against EOG3,
# feet/tongue move EOG2.
GLANCE_UV = {1: (+40, 0, -40), 2: (-40, 0, +40), 3: (0, -40, 0), 4: (0, +40, 0)}
GLANCE_S = (0.2, 0.6)  # after the cue


def test_refuses_test_session(tmp_path, monkeypatch):
    monkeypatch.setattr(eog_diagnostics, "load_runs",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("data loaded")))
    config = copy.deepcopy(CONFIG)
    config["eog_diagnostics"]["sessions"] = ["1test"]
    config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    for key in ("direction", "time_resolved"):
        config["eog_diagnostics"][key]["output"] = str(tmp_path / f"{key}.csv")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="test-only"):
        eog_diagnostics.main(["--config", str(path), "--seed", "0"])


def test_bipolar_means_and_index():
    X = np.zeros((2, 3, 10))
    X[:, 0] = 5.0
    X[:, 1] = 2.0
    pairs = derivation_index(["EOG1", "EOG2", "EOG3"], CONFIG["eog_diagnostics"]["direction"]["derivations"])
    assert pairs == [(0, 1), (2, 1), (0, 2)]
    np.testing.assert_allclose(bipolar_means(X, pairs), [[3.0, -2.0, 5.0]] * 2)


def make_run(seed: int, codes: list[int]) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    spacing_s, first_s, cue_s = 8.0, 1.0, CONFIG["dataset"]["cue_s"]
    onsets = ((first_s + spacing_s * np.arange(len(codes))) * SFREQ).astype(int)
    n_times = int(onsets[-1] + spacing_s * SFREQ)
    eeg = rng.standard_normal((4, n_times)) * 1e-5
    eog = rng.standard_normal((3, n_times)) * 1e-5
    stim = np.zeros(n_times)
    for onset, code in zip(onsets, codes):
        stim[onset] = code
        lo, hi = (onset + int((cue_s + t) * SFREQ) for t in GLANCE_S)
        eog[:, lo:hi] += np.array(GLANCE_UV[code])[:, None] * 1e-6
    info = mne.create_info([f"EEG{i}" for i in range(4)] + ["EOG1", "EOG2", "EOG3", "STI"], SFREQ,
                           ch_types=["eeg"] * 4 + ["eog"] * 3 + ["stim"])
    return mne.io.RawArray(np.vstack([eeg, eog, stim]), info, verbose=False)


@pytest.fixture(scope="module")
def diagnostics():
    config = copy.deepcopy(CONFIG)
    config["windows"] |= {"lengths_s": [2.0], "standard_s": 2.0}
    config["eog_diagnostics"]["time_resolved"] |= {"first_start_s": 0.5, "last_start_s": 3.0, "step_s": 0.5}
    rng = np.random.default_rng(42)  # random class order, as in the recordings: no trial predicts the next
    runs = [make_run(seed, list(rng.permutation([1, 2, 3, 4] * 6))) for seed in range(3)]
    return subject_diagnostics(runs, EVENT_ID, config, seed=0)


def test_planted_glance_has_the_expected_signs_right_after_the_cue(diagnostics):
    direction, _ = diagnostics
    cue = CONFIG["dataset"]["cue_s"]
    mean = {(r["derivation"], r["class"]): r["mean_uv"] for r in direction
            if r["kind"] == "class_mean_time" and r["start_s"] == cue}
    assert mean[("EOG1-EOG3", "left_hand")] > 0 > mean[("EOG1-EOG3", "right_hand")]
    assert mean[("EOG3-EOG2", "tongue")] < 0 < mean[("EOG3-EOG2", "feet")]  # EOG2 rises for tongue, falls for feet


def test_main_window_rows(diagnostics):
    direction, _ = diagnostics
    main = [r for r in direction if r["kind"] in ("class_mean", "decoding")]
    assert {r["start_s"] for r in main} == {CONFIG["dataset"]["cue_s"] + CONFIG["windows"]["offset_s"]}
    assert sum(r["kind"] == "decoding" for r in main) == 1
    assert sum(r["kind"] == "class_mean" for r in main) == 3 * 4  # derivations x classes


def test_time_resolved_finds_the_glance_after_the_cue_and_not_before(diagnostics):
    _, rows = diagnostics
    bipolar = {r["start_s"]: r for r in rows if r["source"] == BIPOLAR_SOURCE}
    pre_cue = [r["accuracy"] for r in bipolar.values() if r["pre_cue"]]
    assert pre_cue and np.mean(pre_cue) < 0.4
    assert bipolar[CONFIG["dataset"]["cue_s"]]["accuracy"] > 0.8  # window holding the planted glance
    assert {r["source"] for r in rows} == set(CONFIG["eog_diagnostics"]["time_resolved"]["covariance_sources"]) | {
        BIPOLAR_SOURCE}


def test_pre_cue_flag_only_inside_the_interval(diagnostics):
    _, rows = diagnostics
    lo, hi = CONFIG["eog_diagnostics"]["time_resolved"]["pre_cue_s"]
    for row in rows:
        assert row["pre_cue"] == (row["start_s"] >= lo and row["end_s"] <= hi)
