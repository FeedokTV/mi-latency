"""Session layout fixes for datasets MOABB delivers as one raw per session (BCI IV 2b), on synthetic recordings."""

from types import SimpleNamespace

import mne
import numpy as np
import pytest

from mi_latency import data
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import (ARTIFACT_LABEL, DatasetConfig, annotate_mat_artifacts, annotation_spans_s,
                             extract_windows, load_runs, split_runs)

SFREQ = 100.0
EVENT_ID = {"left_hand": 1, "right_hand": 2}
WITHIN_S, BREAK_S = 2.0, 6.0  # trial spacing inside a run / across a break


def make_session(n_runs: int, per_run: int, first_s: float = 1.0, tail_s: float = 3.0,
                 within_s: float = WITHIN_S, break_s: float = BREAK_S) -> mne.io.RawArray:
    """Two EEG channels (a ramp and its negative, so samples are distinct) + stim; trials in blocks."""
    onsets = []
    t = first_s
    for run in range(n_runs):
        for k in range(per_run):
            onsets.append(t)
            t += within_s
        t += break_s - within_s
    n = int((t + tail_s) * SFREQ)
    ramp = np.arange(n, dtype=float)
    stim = np.zeros(n)
    for i, onset in enumerate(onsets):
        stim[int(round(onset * SFREQ))] = 1 + i % 2
    info = mne.create_info(["C3", "C4", "STI"], SFREQ, ch_types=["eeg", "eeg", "stim"])
    return mne.io.RawArray(np.vstack([ramp, -ramp, stim]), info, verbose=False)


def event_samples(raw: mne.io.BaseRaw) -> np.ndarray:
    return data.class_events(raw, EVENT_ID)[:, 0]


# --- split_runs --------------------------------------------------------------


def test_split_runs_cuts_between_blocks_and_keeps_every_sample():
    raw = make_session(n_runs=3, per_run=4)
    runs = split_runs(raw, EVENT_ID, trials_per_run=4)
    assert len(runs) == 3
    assert [len(event_samples(r)) for r in runs] == [4, 4, 4]
    # the runs partition the recording: concatenated samples equal the original ramp
    joined = np.concatenate([r.get_data(picks="eeg")[0] for r in runs])
    np.testing.assert_array_equal(joined, raw.get_data(picks="eeg")[0])
    # absolute event positions are unchanged
    np.testing.assert_array_equal(np.concatenate([event_samples(r) for r in runs]), event_samples(raw))


def test_split_runs_cut_lies_in_the_break():
    raw = make_session(n_runs=2, per_run=3)
    first, second = split_runs(raw, EVENT_ID, trials_per_run=3)
    last_of_first = event_samples(first)[-1] / SFREQ
    first_of_second = event_samples(second)[0] / SFREQ
    cut = second.first_samp / SFREQ
    assert last_of_first + WITHIN_S < cut < first_of_second  # more than one trial spacing after the block


def test_split_runs_single_run_is_the_raw_itself():
    raw = make_session(n_runs=1, per_run=5)
    assert split_runs(raw, EVENT_ID, trials_per_run=5) == [raw]


@pytest.mark.parametrize("trials_per_run", [5, 7])
def test_split_runs_rejects_trials_not_forming_whole_runs(trials_per_run):
    raw = make_session(n_runs=3, per_run=4)
    with pytest.raises(ValueError, match="whole runs"):
        split_runs(raw, EVENT_ID, trials_per_run)


def test_split_runs_rejects_a_cut_inside_a_run():
    raw = make_session(n_runs=3, per_run=4)
    with pytest.raises(ValueError, match="inside a run"):
        split_runs(raw, EVENT_ID, trials_per_run=6)  # 12 trials, but the blocks are 4 long


def test_split_runs_rejects_uniform_spacing():
    raw = make_session(n_runs=2, per_run=4, break_s=WITHIN_S)  # no break at all
    with pytest.raises(ValueError, match="inside a run"):
        split_runs(raw, EVENT_ID, trials_per_run=4)


@pytest.mark.parametrize("bad", [0, -1])
def test_split_runs_rejects_non_positive(bad):
    with pytest.raises(ValueError, match="positive"):
        split_runs(make_session(1, 2), EVENT_ID, bad)


def test_split_runs_keeps_annotations_of_each_run():
    raw = make_session(n_runs=2, per_run=2)
    samples = event_samples(raw)
    struct = SimpleNamespace(trial=samples + 1, artifacts=np.array([0, 1, 1, 0]))
    marked = annotate_mat_artifacts(raw, struct, EVENT_ID, onset_s=0.0, duration_s=1.0)
    first, second = split_runs(marked, EVENT_ID, trials_per_run=2)
    assert list(first.annotations.description) == [ARTIFACT_LABEL]
    assert list(second.annotations.description) == [ARTIFACT_LABEL]


# --- annotate_mat_artifacts ---------------------------------------------------


def test_mat_marks_become_annotations_on_the_flagged_trials():
    raw = make_session(n_runs=1, per_run=4)
    samples = event_samples(raw)
    struct = SimpleNamespace(trial=samples + 1, artifacts=np.array([1, 0, 0, 1]))  # .mat positions are 1-based
    out = annotate_mat_artifacts(raw, struct, EVENT_ID, onset_s=0.5, duration_s=2.0)
    spans = annotation_spans_s(out, ARTIFACT_LABEL)
    assert spans.shape == (2, 2)
    np.testing.assert_allclose(spans[:, 0], samples[[0, 3]] / SFREQ + 0.5)
    np.testing.assert_allclose(spans[:, 1] - spans[:, 0], 2.0)
    assert len(raw.annotations) == 0  # the input is untouched


def test_mat_marks_reach_the_trial_artifact_flags():
    raw = make_session(n_runs=1, per_run=4)
    struct = SimpleNamespace(trial=event_samples(raw) + 1, artifacts=np.array([0, 1, 0, 0]))
    out = annotate_mat_artifacts(raw, struct, EVENT_ID, onset_s=0.5, duration_s=1.0)
    trials = extract_windows([out], EVENT_ID, start_s=0.6, length_s=0.5, trial_span_s=(0.5, 1.5),
                             artifact_label=ARTIFACT_LABEL)
    assert trials.artifact.tolist() == [False, True, False, False]


def test_mat_marks_on_a_raw_with_nonzero_first_samp():
    raw = make_session(n_runs=1, per_run=3).crop(0.5, None)
    assert raw.first_samp > 0
    samples = event_samples(raw)
    struct = SimpleNamespace(trial=samples + 1, artifacts=np.array([0, 0, 1]))
    out = annotate_mat_artifacts(raw, struct, EVENT_ID, onset_s=0.0, duration_s=1.0)
    spans = annotation_spans_s(out, ARTIFACT_LABEL)
    np.testing.assert_allclose(spans[0, 0], (samples[2] - raw.first_samp) / SFREQ)


def test_mat_marks_accept_any_trial_order_but_not_other_positions():
    raw = make_session(n_runs=1, per_run=3)
    samples = event_samples(raw)
    annotate_mat_artifacts(raw, SimpleNamespace(trial=samples[::-1] + 1, artifacts=[0, 0, 0]), EVENT_ID, 0.0, 1.0)
    with pytest.raises(ValueError, match="trial positions differ"):
        annotate_mat_artifacts(raw, SimpleNamespace(trial=samples + 2, artifacts=[0, 0, 0]), EVENT_ID, 0.0, 1.0)
    with pytest.raises(ValueError, match="trial positions differ"):
        annotate_mat_artifacts(raw, SimpleNamespace(trial=samples[:2] + 1, artifacts=[0, 0]), EVENT_ID, 0.0, 1.0)


def test_mat_marks_reject_wrong_flag_count_and_a_second_marking():
    raw = make_session(n_runs=1, per_run=3)
    samples = event_samples(raw)
    with pytest.raises(ValueError, match="artifact flags"):
        annotate_mat_artifacts(raw, SimpleNamespace(trial=samples + 1, artifacts=[0, 1]), EVENT_ID, 0.0, 1.0)
    struct = SimpleNamespace(trial=samples + 1, artifacts=[0, 0, 1])
    once = annotate_mat_artifacts(raw, struct, EVENT_ID, 0.0, 1.0)
    with pytest.raises(ValueError, match="already carries"):
        annotate_mat_artifacts(once, struct, EVENT_ID, 0.0, 1.0)


def test_mat_marks_keep_other_annotations_in_place():
    """MOABB attaches class-name annotations to every raw; they must survive, at their positions."""
    raw = make_session(n_runs=1, per_run=3)
    samples = event_samples(raw)
    raw.set_annotations(mne.Annotations([samples[1] / SFREQ], [0.5], ["left_hand"]))
    out = annotate_mat_artifacts(raw, SimpleNamespace(trial=samples + 1, artifacts=[1, 0, 0]), EVENT_ID, 0.0, 1.0)
    assert sorted(out.annotations.description) == [ARTIFACT_LABEL, "left_hand"]
    np.testing.assert_allclose(annotation_spans_s(out, "left_hand"), [[samples[1] / SFREQ, samples[1] / SFREQ + 0.5]])
    np.testing.assert_allclose(annotation_spans_s(out, ARTIFACT_LABEL), [[samples[0] / SFREQ, samples[0] / SFREQ + 1]])


# --- DatasetConfig keys ---------------------------------------------------------

BASE = {"name": "X", "subjects": [1], "train_sessions": ["a", "b"], "test_sessions": ["c"], "data_dir": "data",
        "cue_s": 3, "imagery_end_s": 7}


def test_config_without_layout_keys_has_moabb_annotation_option():
    cfg = DatasetConfig.from_dict(BASE)
    assert cfg.trials_per_run is None and cfg.mat_artifacts is None
    assert cfg.dataset_options == {"artifact_handling": "annotate"}


def test_config_layout_keys_are_parsed():
    cfg = DatasetConfig.from_dict(BASE | {"trials_per_run": {"b": "40", "c": 40},
                                          "mat_artifacts": {"a": ["F{subject}.mat", 0], "b": ["F{subject}.mat", "1"],
                                                            "c": ["G{subject}.mat", 0]}})
    assert cfg.trials_per_run == {"b": 40, "c": 40}
    assert cfg.mat_artifacts == {"a": ("F{subject}.mat", 0), "b": ("F{subject}.mat", 1), "c": ("G{subject}.mat", 0)}
    assert cfg.dataset_options == {}  # the marks come from the files, MOABB gets no option


def test_config_rejects_trials_per_run_for_unknown_session_or_zero():
    with pytest.raises(ValueError, match="not in the config"):
        DatasetConfig.from_dict(BASE | {"trials_per_run": {"zz": 40}})
    with pytest.raises(ValueError, match="positive"):
        DatasetConfig.from_dict(BASE | {"trials_per_run": {"c": 0}})


def test_config_rejects_incomplete_mat_artifacts():
    with pytest.raises(ValueError, match="every session"):
        DatasetConfig.from_dict(BASE | {"mat_artifacts": {"a": ["F.mat", 0]}})


def test_2b_configs_use_the_layout_keys():
    for name in ("classical_2b", "deep_2b"):
        cfg = DatasetConfig.from_dict(load_config(REPO_ROOT / "configs" / f"{name}.yaml")["dataset"])
        assert cfg.name == "BNCI2014_004"
        assert set(cfg.trials_per_run) == {"2train", "3test", "4test"}  # feedback sessions only
        assert set(cfg.mat_artifacts) == set(cfg.train_sessions) | set(cfg.test_sessions)


# --- load_runs ---------------------------------------------------------------------


class StubDataset:
    event_id = EVENT_ID

    def __init__(self, sessions):
        self.sessions = sessions

    def get_data(self, subjects):
        return {subjects[0]: self.sessions}


def test_load_runs_without_layout_keys_is_load_subject(tmp_path):
    raw = make_session(1, 2)
    stub = StubDataset({"a": {"0": raw}, "c": {"0": raw}})
    cfg = DatasetConfig.from_dict(BASE | {"train_sessions": ["a"], "data_dir": str(tmp_path)})
    assert load_runs(stub, 1, cfg) == {"a": [raw], "c": [raw]}


def test_load_runs_marks_then_cuts(monkeypatch, tmp_path):
    feedback = make_session(n_runs=2, per_run=2)
    screening = make_session(n_runs=1, per_run=3)
    stub = StubDataset({"a": {"0": screening}, "b": {"0": feedback}, "c": {"0": feedback.copy()}})
    structs = {("S{subject}.mat", 0): SimpleNamespace(trial=event_samples(screening) + 1, artifacts=[1, 0, 0]),
               ("F{subject}.mat", 0): SimpleNamespace(trial=event_samples(feedback) + 1, artifacts=[0, 0, 1, 1]),
               ("F{subject}.mat", 1): SimpleNamespace(trial=event_samples(feedback) + 1, artifacts=[0, 0, 0, 0])}
    monkeypatch.setattr(data, "subject_file", lambda dataset, cfg, file, subject: file)
    monkeypatch.setattr(data, "mat_struct", lambda path, index: structs[path, index])
    cfg = DatasetConfig.from_dict(BASE | {"data_dir": str(tmp_path), "trials_per_run": {"b": 2, "c": 2},
                                          "mat_artifacts": {"a": ["S{subject}.mat", 0], "b": ["F{subject}.mat", 0],
                                                            "c": ["F{subject}.mat", 1]}})
    sessions = load_runs(stub, 1, cfg)
    assert [len(sessions[s]) for s in "abc"] == [1, 2, 2]
    assert len(sessions["a"][0].annotations) == 1
    assert [len(r.annotations) for r in sessions["b"]] == [0, 2]  # both marks are in the second run
    assert [len(r.annotations) for r in sessions["c"]] == [0, 0]


def test_load_runs_rejects_several_raws_per_session_for_the_layout_keys(tmp_path):
    raw = make_session(1, 2)
    stub = StubDataset({"a": {"0": raw, "1": raw}, "c": {"0": raw}})
    cfg = DatasetConfig.from_dict(BASE | {"train_sessions": ["a"], "data_dir": str(tmp_path),
                                          "trials_per_run": {"a": 2}})
    with pytest.raises(ValueError, match="already has 2 runs"):
        load_runs(stub, 1, cfg)


def test_mat_struct_index_out_of_range(tmp_path):
    from scipy.io import savemat
    path = tmp_path / "x.mat"
    savemat(path, {"data": np.array([{"trial": [1]}], dtype=object)})
    with pytest.raises(IndexError, match="holds 1 structs"):
        data.mat_struct(path, 1)
