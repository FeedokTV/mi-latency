"""Unit tests for per-window epoching and artifact flags in data.py (synthetic runs, no download needed)."""

import mne
import numpy as np
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import (DatasetConfig, Trials, WindowConfig, annotation_spans_s, extract_windows,
                             window_samples)

SFREQ = 250.0
EVENT_ID = {"left_hand": 1, "right_hand": 2}
ARTIFACT = "bnci_artifact"
SPAN = (2.0, 6.0)  # trial span after the event that an artifact mark must overlap (imagery, desc_2a.pdf)


def make_run(events: list[tuple[int, int]], n_times: int, artifacts_s: list[tuple[float, float]] = ()) -> mne.io.RawArray:
    """EEG channels whose value equals the sample index (channel 1: index + 0.5), a stim channel with the
    given (sample, code) events, and artifact annotations given as (onset, duration) in seconds."""
    index = np.arange(n_times, dtype=float)
    stim = np.zeros(n_times)
    for sample, code in events:
        stim[sample] = code
    info = mne.create_info(["C3", "C4", "STI"], SFREQ, ch_types=["eeg", "eeg", "stim"])
    raw = mne.io.RawArray(np.vstack([index, index + 0.5, stim]), info, verbose=False)
    if artifacts_s:
        onsets, durations = zip(*artifacts_s)
        raw.set_annotations(mne.Annotations(onsets, durations, [ARTIFACT] * len(onsets)))
    return raw


def windows(runs, start_s=2.5, length_s=1.0, **kwargs) -> Trials:
    return extract_windows(runs, EVENT_ID, start_s, length_s, SPAN, ARTIFACT, **kwargs)


# --- window_samples ----------------------------------------------------------


@pytest.mark.parametrize(("length_s", "expected"), [(0.5, 125), (1.0, 250), (1.5, 375), (2.0, 500), (3.0, 750),
                                                    (0.003, 1)])
def test_window_samples(length_s, expected):
    assert window_samples(length_s, SFREQ) == expected


@pytest.mark.parametrize("length_s", [0.0, 0.001, -1.0])
def test_window_samples_rejects_empty_window(length_s):
    with pytest.raises(ValueError, match="no sample"):
        window_samples(length_s, SFREQ)


# --- extract_windows: position and length ------------------------------------


def test_window_has_exact_length_and_starts_at_event_plus_start():
    trials = windows([make_run([(100, 1)], n_times=2000)], start_s=2.5, length_s=1.0)
    assert trials.X.shape == (1, 2, 250)
    start = 100 + 625
    np.testing.assert_array_equal(trials.X[0, 0], np.arange(start, start + 250))


def test_no_sample_before_start_or_after_end_is_read():
    trials = windows([make_run([(100, 1), (1200, 2)], n_times=3000)], start_s=2.5, length_s=0.5)
    for window, event in zip(trials.X[:, 0], [100, 1200]):
        assert window.min() == event + 625
        assert window.max() == event + 625 + 125 - 1


def test_channels_kept_in_order_and_stim_dropped():
    trials = windows([make_run([(100, 1)], n_times=2000)])
    np.testing.assert_array_equal(trials.X[0, 1] - trials.X[0, 0], 0.5)


def test_picks_select_channels():
    trials = windows([make_run([(100, 1)], n_times=2000)], picks=["C4"])
    assert trials.X.shape[1] == 1
    assert trials.X[0, 0, 0] == 100 + 625 + 0.5


def test_window_relative_to_run_start_after_crop():
    raw = make_run([(500, 1)], n_times=3000).crop(tmin=200 / SFREQ)  # first_samp = 200
    trials = windows([raw], start_s=2.5, length_s=1.0)
    assert trials.X[0, 0, 0] == 500 + 625  # value = original sample index


@pytest.mark.parametrize("length_s", [0.5, 1.0, 1.5, 2.0, 3.0])
def test_every_grid_length_has_exact_samples(length_s):
    trials = windows([make_run([(100, 1), (2100, 2)], n_times=5000)], length_s=length_s)
    assert trials.X.shape == (2, 2, round(length_s * SFREQ))


# --- extract_windows: run edges ----------------------------------------------


def test_window_ending_exactly_at_run_end_is_kept():
    n_times = 100 + 625 + 250
    trials = windows([make_run([(100, 1)], n_times=n_times)])
    assert trials.X[0, 0, -1] == n_times - 1


def test_window_past_run_end_raises():
    with pytest.raises(ValueError, match="leaves the run"):
        windows([make_run([(100, 1)], n_times=100 + 625 + 249)])


def test_window_before_run_start_raises():
    with pytest.raises(ValueError, match="leaves the run"):
        windows([make_run([(100, 1)], n_times=2000)], start_s=-1.0)


# --- extract_windows: labels, runs, input checks ------------------------------


def test_labels_and_run_index_in_recording_order():
    runs = [make_run([(100, 2), (1200, 1)], n_times=3000), make_run([(7, 9)], n_times=3000),
            make_run([(100, 1)], n_times=3000)]
    trials = windows(runs)
    assert list(trials.y) == ["right_hand", "left_hand", "left_hand"]
    assert list(trials.run) == [0, 0, 2]  # run 1 has no class events and is skipped
    assert len(trials) == 3


def test_unknown_event_codes_are_ignored():
    trials = windows([make_run([(100, 1), (600, 7)], n_times=3000)])
    assert list(trials.y) == ["left_hand"]


def test_no_class_events_raises():
    with pytest.raises(ValueError, match="no events"):
        windows([make_run([(100, 7)], n_times=3000)])


def test_no_runs_raises():
    with pytest.raises(ValueError, match="no runs"):
        windows([])


def test_mixed_sampling_rates_raise():
    other = make_run([(100, 1)], n_times=3000).resample(125.0, verbose=False)
    with pytest.raises(ValueError, match="sampling rates"):
        windows([make_run([(100, 1)], n_times=3000), other])


# --- artifact flags ----------------------------------------------------------


def test_artifact_flag_marks_only_the_overlapping_trial():
    # events at 0.4 s and 8.4 s; the mark covers the second trial's imagery span
    run = make_run([(100, 1), (2100, 2)], n_times=5000, artifacts_s=[(8.4 + 2.0, 4.0)])
    trials = windows([run])
    assert list(trials.artifact) == [False, True]
    assert trials.artifact.dtype == bool


def test_artifact_touching_span_edges_does_not_flag():
    # first trial's span is [2.4, 6.4) s: a mark ending at 2.4 s or starting at 6.4 s does not overlap it
    run = make_run([(100, 1)], n_times=3000, artifacts_s=[(1.4, 1.0), (6.4, 1.0)])
    assert list(windows([run]).artifact) == [False]


def test_artifact_partially_overlapping_span_flags():
    run = make_run([(100, 1)], n_times=3000, artifacts_s=[(6.3, 1.0)])
    assert list(windows([run]).artifact) == [True]


def test_artifact_flag_ignores_other_annotations():
    run = make_run([(100, 1)], n_times=3000)
    run.set_annotations(mne.Annotations([2.4], [4.0], ["left_hand"]))
    assert list(windows([run]).artifact) == [False]


def test_artifact_flag_does_not_depend_on_window():
    run = make_run([(100, 1)], n_times=3000, artifacts_s=[(5.0, 0.5)])  # inside the span, after a 0.5 s window
    assert list(windows([run], start_s=2.5, length_s=0.5).artifact) == [True]


def test_artifact_flags_stay_aligned_over_runs():
    runs = [make_run([(100, 1), (2100, 2)], n_times=5000, artifacts_s=[(2.4, 4.0)]),
            make_run([(100, 2), (2100, 1)], n_times=5000, artifacts_s=[(10.4, 4.0)])]
    trials = windows(runs)
    assert list(trials.artifact) == [True, False, False, True]
    assert list(trials.y) == ["left_hand", "right_hand", "right_hand", "left_hand"]


def test_artifact_spans_relative_to_run_start_after_crop():
    raw = make_run([(500, 1)], n_times=3000, artifacts_s=[(2.0 + 2.0, 4.0)]).crop(tmin=200 / SFREQ)
    np.testing.assert_allclose(annotation_spans_s(raw, ARTIFACT), [[4.0 - 0.8, 8.0 - 0.8]])
    assert list(windows([raw]).artifact) == [True]


def test_annotation_spans_empty():
    assert annotation_spans_s(make_run([], n_times=100), ARTIFACT).shape == (0, 2)


# --- WindowConfig ------------------------------------------------------------

VALID = {"offset_s": 0.5, "lengths_s": [0.5, 1, 2], "standard_s": 2}


def test_window_config_from_dict_and_start():
    cfg = WindowConfig.from_dict(VALID)
    assert cfg.lengths_s == [0.5, 1.0, 2.0]
    assert cfg.start_s(cue_s=2.0) == 2.5


@pytest.mark.parametrize(("change", "match"), [
    ({"offset_s": -0.1}, "offset_s"),
    ({"lengths_s": []}, "lengths_s"),
    ({"lengths_s": [0.5, 0, 2]}, "lengths_s"),
    ({"lengths_s": [0.5, 2, 2]}, "twice"),
    ({"standard_s": 1.5}, "standard_s"),
])
def test_window_config_rejects_invalid(change, match):
    with pytest.raises(ValueError, match=match):
        WindowConfig.from_dict(VALID | change)


def test_classical_config_windows_fit_inside_imagery():
    config = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
    dataset = DatasetConfig.from_dict(config["dataset"])
    cfg = WindowConfig.from_dict(config["windows"])
    assert cfg.start_s(dataset.cue_s) == dataset.cue_s + 0.5
    assert cfg.start_s(dataset.cue_s) + max(cfg.lengths_s) <= dataset.imagery_end_s
    assert cfg.lengths_s == [0.5, 1.0, 1.5, 2.0, 3.0]
