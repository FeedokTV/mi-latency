"""Leakage tests: fit sees only session-T data, predict sees only session-E windows and no labels."""

import hashlib

import mne
import numpy as np
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import extract_windows
from mi_latency.preprocessing import preprocess_raw
from mi_latency.scripts.run_offline import subject_results

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
TRAIN, TEST = CONFIG["dataset"]["train_sessions"][0], CONFIG["dataset"]["test_sessions"][0]
EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
SFREQ = 250.0
FIRST_EVENT_S, TRIAL_SPACING_S = 1.0, 8.0  # session T has its first trial >= 1 s into a run, spacing >= 7.58 s
N_EEG = 4


def make_run(seed: int, codes: list[int], artifact_trials: tuple[int, ...] = ()) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    onsets_s = FIRST_EVENT_S + TRIAL_SPACING_S * np.arange(len(codes))
    n_times = int((onsets_s[-1] + TRIAL_SPACING_S) * SFREQ)
    stim = np.zeros(n_times)
    stim[(onsets_s * SFREQ).astype(int)] = codes
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["EOG", "STI"], SFREQ,
                           ch_types=["eeg"] * N_EEG + ["eog", "stim"])
    raw = mne.io.RawArray(np.vstack([rng.standard_normal((N_EEG + 1, n_times)), stim]), info, verbose=False)
    span = CONFIG["dataset"]["cue_s"], CONFIG["dataset"]["imagery_end_s"]
    raw.set_annotations(mne.Annotations([onsets_s[i] + span[0] for i in artifact_trials],
                                        [span[1] - span[0]] * len(artifact_trials),
                                        [CONFIG["artifacts"]["annotation"]] * len(artifact_trials)))
    return raw


def make_sessions(test_seed: int = 100, test_codes: tuple[list[int], list[int]] | None = None,
                  test_artifacts: tuple[int, ...] = (0, 5)) -> dict[str, list[mne.io.RawArray]]:
    test_codes = test_codes or ([4, 3, 2, 1, 1, 2, 3, 4], [2, 4, 1, 3, 3, 1, 4, 2])
    return {
        TRAIN: [make_run(0, [1, 2, 3, 4, 1, 2, 3, 4], (1,)), make_run(1, [4, 3, 2, 1, 4, 3, 2, 1], (2, 6))],
        TEST: [make_run(test_seed, test_codes[0], test_artifacts), make_run(test_seed + 1, test_codes[1])],
    }


def fingerprints(X: np.ndarray) -> tuple[str, ...]:
    return tuple(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X)


class SpyDecoder:
    def __init__(self, own_log: list[dict], shared_log: list[dict]):
        self.logs = own_log, shared_log

    def _record(self, entry: dict) -> None:
        for log in self.logs:
            log.append(entry)

    def fit(self, X, y, *args, **kwargs):
        assert not args and not kwargs, "fit got more than (X, y)"
        self._record({"call": "fit", "trials": fingerprints(X), "n_samples": X.shape[-1], "y": tuple(y)})
        self.first_class_ = y[0]
        return self

    def predict(self, X, *args, **kwargs):
        assert not args and not kwargs, "predict got more than X"
        self._record({"call": "predict", "trials": fingerprints(X), "n_samples": X.shape[-1]})
        return np.full(len(X), self.first_class_)


def run_with_spies(sessions) -> tuple[list[dict], list[list[dict]], tuple]:
    shared, per_model = [], []

    def make_model(name):
        per_model.append([])
        return SpyDecoder(per_model[-1], shared)

    return shared, per_model, subject_results(sessions, EVENT_ID, CONFIG, make_model)


def expected_windows(runs) -> dict[int, tuple[tuple[str, ...], tuple[str, ...]]]:
    pre = CONFIG["preprocessing"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]
    start = CONFIG["dataset"]["cue_s"] + CONFIG["windows"]["offset_s"]
    span = CONFIG["dataset"]["cue_s"], CONFIG["dataset"]["imagery_end_s"]
    out = {}
    for length in CONFIG["windows"]["lengths_s"]:
        trials = extract_windows(filtered, EVENT_ID, start, length, span, CONFIG["artifacts"]["annotation"])
        out[trials.X.shape[-1]] = (fingerprints(trials.X), tuple(trials.y))
    return out


@pytest.fixture(scope="module")
def sessions():
    return make_sessions()


@pytest.fixture(scope="module")
def spied(sessions):
    return run_with_spies(sessions)


def test_fit_sees_exactly_the_training_trials(sessions, spied):
    log, _, _ = spied
    train = expected_windows(sessions[TRAIN])
    test_prints = {p for prints, _ in expected_windows(sessions[TEST]).values() for p in prints}
    fits = [entry for entry in log if entry["call"] == "fit"]
    assert len(fits) == len(CONFIG["windows"]["lengths_s"]) * len(CONFIG["decoders"])
    for entry in fits:
        assert entry["trials"] == train[entry["n_samples"]][0]
        assert not set(entry["trials"]) & test_prints


def test_fit_gets_training_labels_only(sessions, spied):
    log, _, _ = spied
    train = expected_windows(sessions[TRAIN])
    test = expected_windows(sessions[TEST])
    for entry in (e for e in log if e["call"] == "fit"):
        assert entry["y"] == train[entry["n_samples"]][1]
        assert entry["y"] != test[entry["n_samples"]][1]  # the label orders differ, so the check can fail


def test_predict_sees_exactly_the_test_windows_and_no_labels(sessions, spied):
    log, _, _ = spied
    test = expected_windows(sessions[TEST])
    train_prints = {p for prints, _ in expected_windows(sessions[TRAIN]).values() for p in prints}
    predicts = [entry for entry in log if entry["call"] == "predict"]
    assert len(predicts) == len(CONFIG["windows"]["lengths_s"]) * len(CONFIG["decoders"])
    for entry in predicts:
        assert entry["trials"] == test[entry["n_samples"]][0]
        assert not set(entry["trials"]) & train_prints
        assert "y" not in entry


def test_each_window_and_decoder_gets_a_fresh_model_fitted_once_before_predict(spied):
    _, per_model, _ = spied
    assert len(per_model) == len(CONFIG["windows"]["lengths_s"]) * len(CONFIG["decoders"])
    for model_log in per_model:
        assert [entry["call"] for entry in model_log] == ["fit", "predict"]


def test_training_side_does_not_change_when_session_e_changes(spied):
    other = make_sessions(test_seed=999, test_codes=([1, 1, 2, 2, 3, 3, 4, 4], [4, 4, 3, 3, 2, 2, 1, 1]),
                          test_artifacts=(1, 2, 3))
    log, _, _ = spied
    other_log, _, _ = run_with_spies(other)
    fits = [e for e in log if e["call"] == "fit"]
    assert fits == [e for e in other_log if e["call"] == "fit"]
    assert [e for e in log if e["call"] == "predict"] != [e for e in other_log if e["call"] == "predict"]


def test_results_score_the_test_session(sessions, spied):
    _, _, (rows, predictions) = spied
    test = expected_windows(sessions[TEST])
    n_test = len(next(iter(test.values()))[1])
    n_marked = 2  # test_artifacts=(0, 5) in the first test run
    for row in rows:
        assert row["n_trials"] == n_test
        assert row["n_train"] == 16
        assert row["artifact_free_n_trials"] == n_test - n_marked
    for (decoder, window), group in predictions.groupby(["decoder", "window_s"]):
        samples = round(window * SFREQ)
        assert tuple(group["y_true"]) == test[samples][1]
        assert group["artifact"].sum() == n_marked


# --- with a per-run EOG correction -------------------------------------------------------------


def run_fingerprint(raw) -> str:
    return hashlib.sha256(raw.get_data().tobytes()).hexdigest()


def test_correction_is_applied_once_to_every_run_of_both_sessions(sessions):
    seen = []

    def correct(raw):
        seen.append(run_fingerprint(raw))
        return raw.copy()

    subject_results(sessions, EVENT_ID, CONFIG, lambda name: SpyDecoder([], []), correct)
    expected = [run_fingerprint(raw) for name in (TRAIN, TEST) for raw in sessions[name]]
    assert sorted(seen) == sorted(expected)


def test_corrected_training_side_does_not_change_when_session_e_changes():
    def correct(raw):  # stands in for a fixed linear map fitted on T
        return raw.copy().apply_function(lambda x: 0.5 * x, picks="eeg")

    def fits(sessions):
        shared = []
        subject_results(sessions, EVENT_ID, CONFIG, lambda name: SpyDecoder([], shared), correct)
        return [e for e in shared if e["call"] == "fit"]

    other = make_sessions(test_seed=999, test_codes=([1, 1, 2, 2, 3, 3, 4, 4], [4, 4, 3, 3, 2, 2, 1, 1]))
    assert fits(make_sessions()) == fits(other)


# --- deep decoders: validation and early stopping --------------------------------------------------------

DEEP_CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
FIXED_EPOCHS_CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a_fixed_epochs.yaml")  # no validation run, BN recomputed
# One epoch and small batches, so the 8 synthetic training trials fill batches (drop_last).
DEEP_TEST_SETTINGS = {"max_epochs": 1, "batch_size": 4}


def run_deep_with_recorders(sessions, monkeypatch, config=DEEP_CONFIG) -> list[dict]:
    import mi_latency.decoders.deep as deep
    from braindecode import EEGClassifier
    from skorch.helper import predefined_split

    from mi_latency.decoders import make_decoder

    calls, validation, batchnorm = [], [], []
    original_recompute = deep.recompute_batchnorm

    def recording_split(dataset):
        validation.append(dataset)
        return predefined_split(dataset)

    class Recording(EEGClassifier):  # the originals, so repeated calls never wrap each other's recorders
        def fit(self, X, y=None, **kwargs):
            calls.append({"train": fingerprints(X), "valid": fingerprints(validation[-1].X) if self.train_split
                          else (), "n_samples": X.shape[-1]})
            return super().fit(X, y, **kwargs)

    def recording_recompute(module, X, batch_size):
        batchnorm.append(fingerprints(np.asarray(X, dtype=np.float32)))
        return original_recompute(module, X, batch_size)

    monkeypatch.setattr(deep, "predefined_split", recording_split)
    monkeypatch.setattr(deep, "EEGClassifier", Recording)
    monkeypatch.setattr(deep, "recompute_batchnorm", recording_recompute)

    def make_model(name):
        return make_decoder(name, config["decoders"][name] | DEEP_TEST_SETTINGS, seed=0)

    subject_results(sessions, EVENT_ID, config, make_model)
    if batchnorm:
        assert len(batchnorm) == len(calls)
        for call, prints in zip(calls, batchnorm):
            call["batchnorm"] = prints
    return calls


def expected_deep_inputs(runs, scale: float) -> dict[int, tuple[tuple[str, ...], tuple[str, ...]]]:
    pre = DEEP_CONFIG["preprocessing"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]
    start = DEEP_CONFIG["dataset"]["cue_s"] + DEEP_CONFIG["windows"]["offset_s"]
    span = DEEP_CONFIG["dataset"]["cue_s"], DEEP_CONFIG["dataset"]["imagery_end_s"]
    out = {}
    for length in DEEP_CONFIG["windows"]["lengths_s"]:
        trials = extract_windows(filtered, EVENT_ID, start, length, span, DEEP_CONFIG["artifacts"]["annotation"])
        X = (trials.X * scale).astype(np.float32)
        last = trials.run == trials.run.max()
        out[X.shape[-1]] = fingerprints(X[~last]), fingerprints(X[last])
    return out


def test_deep_configs_scale_inputs_alike():
    assert len({params["input_scale"] for params in DEEP_CONFIG["decoders"].values()}) == 1


def test_deep_training_and_validation_come_from_session_t_only(monkeypatch):
    sessions = make_sessions()
    scale = next(iter(DEEP_CONFIG["decoders"].values()))["input_scale"]
    calls = run_deep_with_recorders(sessions, monkeypatch)
    train = expected_deep_inputs(sessions[TRAIN], scale)
    test_prints = {p for prints in expected_deep_inputs(sessions[TEST], scale).values() for side in prints
                   for p in side}
    assert len(calls) == len(DEEP_CONFIG["windows"]["lengths_s"]) * len(DEEP_CONFIG["decoders"])
    for call in calls:
        train_prints, valid_prints = train[call["n_samples"]]
        assert call["train"] == train_prints  # runs before the last run of session T
        assert call["valid"] == valid_prints  # the last run of session T, for checkpointing / early stopping
        assert not (set(call["train"]) | set(call["valid"])) & test_prints


def test_deep_training_side_does_not_change_when_session_e_changes(monkeypatch):
    other = make_sessions(test_seed=999, test_codes=([1, 1, 2, 2, 3, 3, 4, 4], [4, 4, 3, 3, 2, 2, 1, 1]),
                          test_artifacts=(1, 2, 3))
    assert run_deep_with_recorders(make_sessions(), monkeypatch) == run_deep_with_recorders(other, monkeypatch)


def test_fixed_epochs_training_and_batchnorm_use_all_of_session_t_only(monkeypatch):
    sessions = make_sessions()
    scale = next(iter(FIXED_EPOCHS_CONFIG["decoders"].values()))["input_scale"]
    calls = run_deep_with_recorders(sessions, monkeypatch, FIXED_EPOCHS_CONFIG)
    train = {n: train + valid for n, (train, valid) in expected_deep_inputs(sessions[TRAIN], scale).items()}
    test_prints = {p for prints in expected_deep_inputs(sessions[TEST], scale).values() for side in prints
                   for p in side}
    assert len(calls) == len(FIXED_EPOCHS_CONFIG["windows"]["lengths_s"]) * len(FIXED_EPOCHS_CONFIG["decoders"])
    for call in calls:
        assert sorted(call["train"]) == sorted(train[call["n_samples"]]) and call["valid"] == ()
        assert sorted(call["batchnorm"]) == sorted(call["train"])
        assert not set(call["train"]) & test_prints


def test_fixed_epochs_training_side_does_not_change_when_session_e_changes(monkeypatch):
    other = make_sessions(test_seed=999, test_codes=([1, 1, 2, 2, 3, 3, 4, 4], [4, 4, 3, 3, 2, 2, 1, 1]),
                          test_artifacts=(1, 2, 3))
    assert (run_deep_with_recorders(make_sessions(), monkeypatch, FIXED_EPOCHS_CONFIG)
            == run_deep_with_recorders(other, monkeypatch, FIXED_EPOCHS_CONFIG))


# --- the 2b layout: screening sessions whole, the feedback sessions cut into runs -----------------

P5_CONFIG = load_config(REPO_ROOT / "configs" / "deep_2b.yaml")
P5_EVENT_ID = {"left_hand": 1, "right_hand": 2}
P5_TRAIN, P5_TEST = P5_CONFIG["dataset"]["train_sessions"], P5_CONFIG["dataset"]["test_sessions"]


def make_2b_sessions() -> dict[str, list[mne.io.RawArray]]:
    codes = [1, 2, 2, 1, 1, 2, 1, 2]
    return {P5_TRAIN[0]: [make_run(10, codes)], P5_TRAIN[1]: [make_run(11, codes[::-1])],
            P5_TRAIN[2]: [make_run(12, codes), make_run(13, codes[::-1])],
            P5_TEST[0]: [make_run(20, codes)], P5_TEST[1]: [make_run(21, codes[::-1]), make_run(22, codes)]}


def p5_deep_prints(runs, scale: float) -> dict[int, tuple[str, ...]]:
    pre, ds = P5_CONFIG["preprocessing"], P5_CONFIG["dataset"]
    filtered = [preprocess_raw(raw, *pre["band_hz"], pre["filter_order"]) for raw in runs]
    start, span = ds["cue_s"] + P5_CONFIG["windows"]["offset_s"], (ds["cue_s"], ds["imagery_end_s"])
    out = {}
    for length in P5_CONFIG["windows"]["lengths_s"]:
        trials = extract_windows(filtered, P5_EVENT_ID, start, length, span, P5_CONFIG["artifacts"]["annotation"])
        out[trials.X.shape[-1]] = fingerprints((trials.X * scale).astype(np.float32))
    return out


def test_2b_layout_validation_is_the_last_run_of_the_feedback_training_session(monkeypatch):
    sessions = make_2b_sessions()
    scale = next(iter(P5_CONFIG["decoders"].values()))["input_scale"]
    calls = run_deep_with_recorders(sessions, monkeypatch, P5_CONFIG)
    train_runs = [raw for name in P5_TRAIN for raw in sessions[name]]
    fit, valid = p5_deep_prints(train_runs[:-1], scale), p5_deep_prints(train_runs[-1:], scale)
    test_prints = {p for prints in p5_deep_prints([raw for name in P5_TEST for raw in sessions[name]], scale).values()
                   for p in prints}
    assert len(calls) == len(P5_CONFIG["windows"]["lengths_s"]) * len(P5_CONFIG["decoders"])
    for call in calls:
        assert len(call["train"]) == 24 and len(call["valid"]) == 8
        assert call["train"] == fit[call["n_samples"]]    # 01T, 02T and the first run of 03T, in recording order
        assert call["valid"] == valid[call["n_samples"]]  # the last run of 03T only
        assert not (set(call["train"]) | set(call["valid"])) & test_prints
