"""Tests for the fast-mode replay script."""

from copy import deepcopy

import mne
import numpy as np
import pandas as pd
import pytest

import mi_latency.scripts.run_replay as rr
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import extract_windows
from mi_latency.decoders import make_decoder
from mi_latency.preprocessing import preprocess_raw
from mi_latency.replay.pipeline import TICK, Decision

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
CLASSICAL_CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DATA_CONFIG = deepcopy(CLASSICAL_CONFIG) | {"decoders": {"csp_lda": CLASSICAL_CONFIG["decoders"]["csp_lda"],
                                            "tangent_space": CLASSICAL_CONFIG["decoders"]["tangent_space"]}}
DATA_CONFIG["windows"] = DATA_CONFIG["windows"] | {"lengths_s": [0.5, 1.0], "standard_s": 1.0}
SFREQ, N_EEG = 250.0, 6
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
EVENT_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
CUE_S, END_S = CLASSICAL_CONFIG["dataset"]["cue_s"], CLASSICAL_CONFIG["dataset"]["imagery_end_s"]
N_TRIALS = 8


def make_run(seed: int) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    codes = [EVENT_ID[CLASSES[i % 4]] for i in range(N_TRIALS)]
    onsets = ((1.0 + 8.0 * np.arange(N_TRIALS)) * SFREQ).astype(int)
    n_times = onsets[-1] + int(8.0 * SFREQ)
    eeg = rng.standard_normal((N_EEG, n_times)) * 1e-5
    for onset, code in zip(onsets, codes):
        c = code - 1
        eeg[2 * (c % 3):2 * (c % 3) + 2, onset + int(CUE_S * SFREQ):onset + int(END_S * SFREQ)] *= 1.5 + 0.5 * (c // 3)
    stim = np.zeros(n_times)
    stim[onsets] = codes
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["STI"], SFREQ, ch_types=["eeg"] * N_EEG + ["stim"])
    return mne.io.RawArray(np.vstack([eeg, stim]), info, verbose=False)


SESSIONS = {"0train": [make_run(s) for s in (1, 2, 3)], "1test": [make_run(s) for s in (10, 11)]}


def offline(runs, length_s):
    filtered = [preprocess_raw(raw, *CLASSICAL_CONFIG["preprocessing"]["band_hz"], CLASSICAL_CONFIG["preprocessing"]["filter_order"]) for raw in runs]
    return extract_windows(filtered, EVENT_ID, CUE_S + CLASSICAL_CONFIG["windows"]["offset_s"], length_s, (CUE_S, END_S),
                           CLASSICAL_CONFIG["artifacts"]["annotation"])


@pytest.fixture(scope="module")
def fitted():
    models, rows = {}, []
    for length_s in DATA_CONFIG["windows"]["lengths_s"]:
        train, test = offline(SESSIONS["0train"], length_s), offline(SESSIONS["1test"], length_s)
        for name in DATA_CONFIG["decoders"]:
            model = make_decoder(name, DATA_CONFIG["decoders"][name], seed=0).fit(train.X, train.y)
            models[name, length_s] = model
            rows.append(pd.DataFrame({"trial": np.arange(len(test)), "run": test.run, "y_true": test.y,
                                      "y_pred": model.predict(test.X), "decoder": name, "window_s": length_s,
                                      "subject": 1}))
    return models, pd.concat(rows, ignore_index=True)


# --- the subject run -------------------------------------------------------------------------------------------------

def test_fast_subject_equals_offline_and_scores_ticks(fitted):
    models, reference = fitted
    checks, scored = rr.fast_subject(SESSIONS, EVENT_ID, DATA_CONFIG, models, reference, REPLAY_CONFIG)
    assert len(checks) == len(models) * len(SESSIONS["1test"])
    assert checks["all_equal"].all()
    assert (checks["n_probes"] == N_TRIALS).all() and (checks["n_windows_equal"] == N_TRIALS).all()
    assert (checks["n_labels_equal"] == N_TRIALS).all()
    assert (checks["max_abs_diff"] <= REPLAY_CONFIG["fast_mode"]["equivalence"]["atol"]).all()
    # ticks: every scored tick ends inside the imagery period of its trial, labelled with that trial's class
    ticks = scored[scored["trial"] != rr.UNSCORED]
    assert set(scored["run"]) == {0, 1} and set(ticks["trial"]) == set(range(2 * N_TRIALS))
    assert ticks["time_since_cue_s"].between(0, END_S - CUE_S).all()
    assert ((ticks["end_sample"] + 1) % 25 == 0).all()
    assert (ticks["y_true"] == ticks["trial"].map(lambda t: CLASSES[t % 4])).all()
    assert (ticks["correct"] == (ticks["y_pred"] == ticks["y_true"])).all()
    assert scored["decoder"].isin(DATA_CONFIG["decoders"]).all()
    assert set(scored["window_s"]) == set(DATA_CONFIG["windows"]["lengths_s"])
    # trials 0..7 in run 0, 8..15 in run 1
    assert (ticks.loc[ticks["run"] == 1, "trial"] >= N_TRIALS).all()
    assert (scored["command"] == scored["y_pred"].map(REPLAY_CONFIG["replay"]["commands"])).all()


def test_a_differing_reported_label_stops_the_run_with_the_rows_kept(fitted):
    models, reference = fitted
    wrong = reference.copy()
    cell = (wrong["decoder"] == "csp_lda") & (wrong["window_s"] == 0.5) & (wrong["run"] == 1) & (wrong["trial"] == 9)
    wrong.loc[cell, "y_pred"] = wrong.loc[cell, "y_pred"].map(lambda c: CLASSES[(CLASSES.index(c) + 1) % 4])
    with pytest.raises(rr.EquivalenceError, match="run 1: replay differs from offline for csp_lda 0.5 s") as info:
        rr.fast_subject(SESSIONS, EVENT_ID, DATA_CONFIG, models, wrong, REPLAY_CONFIG)
    checks = info.value.checks
    assert len(checks) == len(models) * 2  # run 0 and run 1 were checked, nothing after
    bad = checks[(checks["decoder"] == "csp_lda") & (checks["window_s"] == 0.5) & (checks["run"] == 1)].iloc[0]
    assert bad["n_labels_equal"] == N_TRIALS - 1 and bad["n_windows_equal"] == N_TRIALS and not bad["all_equal"]
    assert checks[checks["run"] == 0]["all_equal"].all()
    assert len(info.value.scored) > 0


def test_nothing_is_fitted(fitted, monkeypatch):
    models, reference = fitted
    for model in models.values():
        monkeypatch.setattr(type(model), "fit", lambda self, *a, **k: pytest.fail("fit called in the replay"))
    rr.fast_subject(SESSIONS, EVENT_ID, DATA_CONFIG, models, reference, REPLAY_CONFIG)


def test_fast_sessions_must_be_the_test_sessions(fitted):
    models, reference = fitted
    config = deepcopy(REPLAY_CONFIG)
    config["fast_mode"]["sessions"] = ["0train"]
    with pytest.raises(ValueError, match="test sessions"):
        rr.fast_subject(SESSIONS, EVENT_ID, DATA_CONFIG, models, reference, config)


# --- pieces ---------------------------------------------------------------------------------------------------------------

def test_step_samples():
    assert rr.step_samples(100, 250.0) == 25
    with pytest.raises(ValueError, match="not a whole number"):
        rr.step_samples(100, 128.0)
    with pytest.raises(ValueError, match="not a whole number"):
        rr.step_samples(1, 250.0)


def decision(end_sample: int, label: str, kind: str = TICK, head: str = "csp_lda@0.5") -> Decision:
    return Decision(head=head, kind=kind, end_sample=end_sample, label=label, command=f"cmd_{label}")


def test_score_ticks_assigns_the_trial_whose_imagery_period_holds_the_window_end():
    onsets = np.array([250, 2250])
    classes = np.array(["feet", "tongue"])
    cue, end = 250 + 500, 250 + 1500  # trial 0: imagery samples 750..1750
    decisions = [decision(cue - 1, "feet"), decision(cue, "feet"), decision(cue + 250, "tongue"), decision(end, "feet"),
                 decision(end + 1, "feet"), decision(2250 + 500, "tongue"), decision(400, "x", kind="probe")]
    scored = rr.score_ticks(decisions, onsets, classes, first_trial=16, cue_s=2.0, imagery_end_s=6.0, sfreq=250.0)
    assert len(scored) == 6  # the probe is not a tick
    assert list(scored["trial"]) == [rr.UNSCORED, 16, 16, 16, rr.UNSCORED, 17]
    np.testing.assert_allclose(scored["time_since_cue_s"].to_numpy()[[1, 2, 3, 5]], [0.0, 1.0, 4.0, 0.0])
    assert list(scored["correct"])[1:4] == [True, False, True]
    assert pd.isna(scored.loc[0, "y_true"]) and pd.isna(scored.loc[0, "correct"])
    assert np.isnan(scored.loc[0, "time_since_cue_s"])
    assert list(scored["decoder"].unique()) == ["csp_lda"] and list(scored["window_s"].unique()) == [0.5]


def test_overlapping_imagery_periods_refused():
    with pytest.raises(ValueError, match="2 trials"):
        rr.score_ticks([decision(800, "feet")], np.array([0, 100]), np.array(["feet", "feet"]), 0, 2.0, 6.0, 250.0)


def scored_frame():
    rows = []
    for subject, acc in ((1, [1, 1, 0, 0]), (2, [1, 0, 0, 0])):
        for t, correct in zip([0.0, 0.1, 0.1, 0.2], acc):
            rows.append({"subject": subject, "decoder": "csp_lda", "window_s": 0.5, "trial": 3, "time_since_cue_s": t,
                         "y_true": "feet", "y_pred": "feet" if correct else "tongue", "correct": bool(correct)})
    rows.append({"subject": 1, "decoder": "csp_lda", "window_s": 0.5, "trial": rr.UNSCORED, "time_since_cue_s": np.nan,
                 "y_true": None, "y_pred": "feet", "correct": None})
    return pd.DataFrame(rows)


def test_accuracy_time_course_aggregates_per_subject_then_over_subjects():
    table = rr.accuracy_time_course(scored_frame(), bin_s=0.1, labels=CLASSES)
    assert list(table["time_since_cue_s"].round(6)) == [0.0, 0.1, 0.2]
    np.testing.assert_allclose(table["accuracy_mean"], [1.0, 0.25, 0.0])  # 0.1 s: subject 1 has 0.5, subject 2 has 0
    np.testing.assert_allclose(table["accuracy_min"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(table["accuracy_max"], [1.0, 0.5, 0.0])
    assert list(table["n_subjects"]) == [2, 2, 2] and list(table["n_ticks"]) == [2, 4, 2]
    assert (table["n_classes"] == 4).all()
    with pytest.raises(ValueError, match="no scored ticks"):
        rr.accuracy_time_course(scored_frame().iloc[-1:], 0.1, CLASSES)


def test_competition_style_kappa_takes_the_best_bin_and_is_labelled_optimistic():
    rows = []
    truth = ["left_hand", "right_hand", "feet", "tongue"] * 2
    for t, n_right in ((0.0, 2), (0.5, 8), (1.0, 4)):
        for i, y in enumerate(truth):
            rows.append({"subject": 1, "decoder": "eegnet", "window_s": 1.0, "trial": i, "time_since_cue_s": t,
                         "y_true": y, "y_pred": y if i < n_right else truth[(i + 1) % 4], "correct": i < n_right})
    kappa = rr.competition_style_kappa(pd.DataFrame(rows), bin_s=0.1, labels=CLASSES)
    assert len(kappa) == 1
    assert kappa.loc[0, "max_kappa"] == pytest.approx(1.0) and kappa.loc[0, "at_time_since_cue_s"] == pytest.approx(0.5)
    assert kappa.loc[0, "n_bins"] == 3 and bool(kappa.loc[0, "optimistic"]) is True


def test_build_heads_and_probe_samples(fitted):
    models, _ = fitted
    heads = rr.build_heads(models, REPLAY_CONFIG["replay"]["commands"], SFREQ, REPLAY_CONFIG["replay"]["step_ms"])
    assert [h.name for h in heads] == [rr.head_name(n, w) for n, w in models]
    assert {h.step_samples for h in heads} == {25}
    assert [h.window_samples for h in heads] == [round(w * SFREQ) for _, w in models]
    from mi_latency.data import WindowConfig
    probes = rr.probe_samples(np.array([250, 2250]), WindowConfig.from_dict(DATA_CONFIG["windows"]), CUE_S, heads, SFREQ)
    assert list(probes["csp_lda@0.5"]) == [250 + 625 + 124, 2250 + 625 + 124]
    assert list(probes["csp_lda@1"]) == [250 + 625 + 249, 2250 + 625 + 249]


def test_seed_and_output_guards(tmp_path):
    with pytest.raises(ValueError, match="not the replayed latency-benchmark seed"):
        rr.check_seed(REPLAY_CONFIG, REPLAY_CONFIG["models"]["seed"] + 1)
    config = deepcopy(REPLAY_CONFIG)
    for key in ("output", "decisions_output", "accuracy_output"):
        config["fast_mode"][key] = str(tmp_path / f"{key}_seed{{seed}}.csv")
    outputs = rr.fast_outputs(config, 0)
    assert {p.name for p in outputs.values()} == {f"{key}_seed0.csv" for key in ("output", "decisions_output",
                                                                                "accuracy_output")}
    outputs["output"].write_text("x")
    with pytest.raises(FileExistsError):
        rr.refuse_existing(outputs.values())


def test_command_line_needs_a_mode():
    with pytest.raises(SystemExit):
        rr.main(["--config", "configs/replay_2a.yaml", "--seed", "0"])
