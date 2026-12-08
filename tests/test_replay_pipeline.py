"""Tests for the replay consumer."""

import itertools

import mne
import numpy as np
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import class_events, extract_windows, window_samples
from mi_latency.decoders import make_decide, make_decoder
from mi_latency.preprocessing import design_bandpass, preprocess_raw
from mi_latency.replay.pipeline import PROBE, TICK, Decision, DecisionHead, Replay, window_end_samples

CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DEEP = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
PARAMS = CLASSICAL["decoders"] | DEEP["decoders"]
REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
ATOL = REPLAY_CONFIG["fast_mode"]["equivalence"]["atol"]
BAND, ORDER = CLASSICAL["preprocessing"]["band_hz"], CLASSICAL["preprocessing"]["filter_order"]
CUE_S, IMAGERY_END_S, OFFSET_S = (CLASSICAL["dataset"]["cue_s"], CLASSICAL["dataset"]["imagery_end_s"],
                                  CLASSICAL["windows"]["offset_s"])
SFREQ = 250.0
STEP = 25
N_EEG, N_CLASSES = 6, 4
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
EVENT_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
COMMANDS = {c: f"cmd_{c}" for c in CLASSES}
VOLTS = 1e-5
SPACING_S = 8.0
CAPACITY = int(4 * SFREQ)


def make_run(seed: int, n_trials: int = 8) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    codes = [EVENT_ID[CLASSES[i % N_CLASSES]] for i in range(n_trials)]
    onsets = ((1.0 + SPACING_S * np.arange(n_trials)) * SFREQ).astype(int)
    n_times = onsets[-1] + int(SPACING_S * SFREQ)
    eeg = rng.standard_normal((N_EEG, n_times)) * VOLTS
    for onset, code in zip(onsets, codes):
        c = code - 1
        span = slice(onset + int(CUE_S * SFREQ), onset + int(IMAGERY_END_S * SFREQ))
        eeg[2 * (c % 3):2 * (c % 3) + 2, span] *= 1.5 + 0.5 * (c // 3)
    stim = np.zeros(n_times)
    stim[onsets] = codes
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["STI"], SFREQ, ch_types=["eeg"] * N_EEG + ["stim"])
    return mne.io.RawArray(np.vstack([eeg, stim]), info, verbose=False)


def offline(runs: list[mne.io.RawArray], length_s: float):
    filtered = [preprocess_raw(raw, *BAND, ORDER) for raw in runs]
    return extract_windows(filtered, EVENT_ID, CUE_S + OFFSET_S, length_s, (CUE_S, IMAGERY_END_S), "none")


def fitted(name: str, length_s: float, runs: list[mne.io.RawArray]):
    params = PARAMS[name] | ({"max_epochs": 3, "batch_size": 8} if name in DEEP["decoders"] else {})
    trials = offline(runs, length_s)
    decoder = make_decoder(name, params, seed=0)
    return decoder.fit(trials.X, trials.y, trials.run) if getattr(decoder, "requires_run", False) \
        else decoder.fit(trials.X, trials.y)


def head(name: str, decide, length_s: float, step: int = STEP) -> DecisionHead:
    return DecisionHead(name=name, decide=decide, window_samples=window_samples(length_s, SFREQ), step_samples=step,
                        commands=COMMANDS)


def probes(raw: mne.io.BaseRaw, length_s: float) -> np.ndarray:
    onsets = class_events(raw, EVENT_ID)[:, 0] - raw.first_samp
    return window_end_samples(onsets, round((CUE_S + OFFSET_S) * SFREQ), window_samples(length_s, SFREQ))


def stream(replay: Replay, raw: mne.io.BaseRaw, chunk: int = 1, stamps=None) -> list[Decision]:
    data = raw.get_data(picks="eeg")
    return [d for start in range(0, data.shape[1], chunk) for d in replay.push(data[:, start:start + chunk], stamps)]


SOS = design_bandpass(*BAND, ORDER, SFREQ)
TRAIN_RUNS = [make_run(seed) for seed in (1, 2, 3)]
TEST_RUN = make_run(seed=10)


# --- equivalence with the offline path --------------------------------------------------------------------------

@pytest.mark.parametrize("name, length_s", [("csp_lda", 0.5), ("csp_lda", 1.5), ("tangent_space", 1.0),
                                            ("tangent_space", 3.0), ("eegnet", 0.5), ("shallow", 2.0)])
def test_probe_windows_and_labels_equal_the_offline_ones(name, length_s):
    decoder = fitted(name, length_s, TRAIN_RUNS)
    expected = offline([TEST_RUN], length_s)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", make_decide(decoder), length_s)])
    replay.start_run({"h": probes(TEST_RUN, length_s)})
    found = [d for d in stream(replay, TEST_RUN) if d.kind == PROBE]
    assert [d.end_sample for d in found] == list(probes(TEST_RUN, length_s))
    for decision, window in zip(found, expected.X):
        np.testing.assert_allclose(decision.window, window, rtol=0, atol=ATOL)
    batch = decoder.predict(expected.X)
    assert len(set(batch)) > 1
    np.testing.assert_array_equal([d.label for d in found], batch)
    assert all(d.command == COMMANDS[d.label] for d in found)


def test_probe_windows_are_bit_identical_to_offline_for_one_sample_chunks():
    # the same recursion sample by sample: documents whether the configured tolerance is even needed
    expected = offline([TEST_RUN], 1.0)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda w: CLASSES[0], 1.0)])
    replay.start_run({"h": probes(TEST_RUN, 1.0)})
    found = [d for d in stream(replay, TEST_RUN) if d.kind == PROBE]
    np.testing.assert_array_equal(np.stack([d.window for d in found]), expected.X)


# --- ticks ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("length_s", [0.5, 1.0, 3.0])
def test_ticks_on_the_step_grid_once_a_window_is_full(length_s):
    w = window_samples(length_s, SFREQ)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[0], length_s)])
    replay.start_run()
    ticks = [d for d in stream(replay, TEST_RUN) if d.kind == TICK]
    n = TEST_RUN.n_times
    ends = [d.end_sample for d in ticks]
    assert ends[0] == -(-w // STEP) * STEP - 1  # the first multiple of the step that holds a window
    assert all((e + 1) % STEP == 0 and e + 1 >= w for e in ends)
    assert ends == list(range(ends[0], n, STEP))
    assert len(ticks) == n // STEP - (-(-w // STEP)) + 1


def test_tick_windows_are_the_last_w_filtered_samples():
    seen = {}

    def keep_first(win):
        seen.setdefault("w", win)
        return CLASSES[0]

    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", keep_first, 0.5)])
    replay.start_run()
    first = [d for d in stream(replay, TEST_RUN) if d.kind == TICK][0]
    filtered = preprocess_raw(TEST_RUN, *BAND, ORDER).get_data(picks="eeg")
    np.testing.assert_allclose(seen["w"], filtered[:, first.end_sample - 124:first.end_sample + 1], rtol=0, atol=ATOL)
    assert first.window is None  # tick windows are not kept


def test_a_probe_on_a_tick_sample_gives_both_decisions():
    length_s = 0.5
    w = window_samples(length_s, SFREQ)
    end = 10 * STEP - 1
    assert end >= w - 1
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[1], length_s)])
    replay.start_run({"h": [end]})
    at_end = [d for d in stream(replay, TEST_RUN) if d.end_sample == end]
    assert [d.kind for d in at_end] == [TICK, PROBE]


@pytest.mark.parametrize("chunk", [7, 25, 100])
def test_chunking_does_not_change_the_decisions(chunk):
    def decisions(size):
        replay = Replay(SOS, N_EEG, CAPACITY, [head("h", make_decide(decoder), 1.0)])
        replay.start_run({"h": probes(TEST_RUN, 1.0)})
        return [(d.kind, d.end_sample, d.label) for d in stream(replay, TEST_RUN, chunk=size)]

    decoder = fitted("csp_lda", 1.0, TRAIN_RUNS)
    assert decisions(chunk) == decisions(1)


# --- runs, heads, stamps ----------------------------------------------------------------------------------------------

def test_start_run_resets_filter_and_buffer_so_the_second_run_equals_offline():
    length_s = 1.0
    second = make_run(seed=11)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[0], length_s)])
    replay.start_run()
    stream(replay, TEST_RUN)
    assert replay.n_received == TEST_RUN.n_times
    replay.start_run({"h": probes(second, length_s)})
    assert replay.n_received == 0
    found = [d for d in stream(replay, second) if d.kind == PROBE]
    np.testing.assert_allclose(np.stack([d.window for d in found]), offline([second], length_s).X, rtol=0, atol=ATOL)


def test_without_reset_the_start_of_the_second_run_differs_from_offline():
    # the mutation the previous test guards against: filter state carried across the run boundary. It shows in the
    # first samples of the run (the stale state's transient); by the first offline window, 2.5 s in, the transient
    # has decayed below the tolerance, so the probes alone would not catch it.
    seen = {}

    def keep_first(win):
        seen.setdefault("w", win)
        return CLASSES[0]

    second = make_run(seed=11)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", keep_first, 0.5)])
    replay.start_run()
    stream(replay, TEST_RUN)
    replay.buffer.reset()  # new sample count, but the filter state is carried over (bypassing start_run on purpose)
    stream(replay, second)
    offline_start = preprocess_raw(second, *BAND, ORDER).get_data(picks="eeg")[:, :125]
    assert not np.allclose(seen["w"], offline_start, rtol=0, atol=ATOL)
    # and with the reset the same window equals the offline one
    seen.clear()
    replay.start_run()
    stream(replay, second)
    np.testing.assert_allclose(seen["w"], offline_start, rtol=0, atol=ATOL)


def test_several_heads_on_one_stream_decide_as_single_heads():
    decoders = {(name, length_s): fitted(name, length_s, TRAIN_RUNS)
                for name, length_s in [("csp_lda", 0.5), ("tangent_space", 1.0), ("csp_lda", 2.0)]}
    heads = [head(f"{name}@{length_s}", make_decide(d), length_s) for (name, length_s), d in decoders.items()]
    shared = Replay(SOS, N_EEG, CAPACITY, heads)
    shared.start_run({h.name: probes(TEST_RUN, float(h.name.split("@")[1])) for h in heads})
    together = stream(shared, TEST_RUN)
    for h in heads:
        alone = Replay(SOS, N_EEG, CAPACITY, [h])
        alone.start_run({h.name: probes(TEST_RUN, float(h.name.split("@")[1]))})
        mine = [(d.kind, d.end_sample, d.label) for d in together if d.head == h.name]
        assert mine == [(d.kind, d.end_sample, d.label) for d in stream(alone, TEST_RUN)]
    # within one sample, heads decide in head order
    names = [h.name for h in heads]
    for _, group in itertools.groupby(together, key=lambda d: d.end_sample):
        order = [d.head for d in group]
        assert order == sorted(order, key=names.index)


def test_stage_times_ordered_and_stamps_passed_through():
    clock = itertools.count(start=1000.0, step=0.5)
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[0], 0.5)], clock=lambda: next(clock))
    replay.start_run()
    decisions = stream(replay, TEST_RUN, stamps={"t_pushed": 1.0, "t_pulled": 2.0})
    for d in decisions:
        t = d.times
        assert (t["t_pushed"], t["t_pulled"]) == (1.0, 2.0)
        assert t["t_filtered"] < t["t_window"] < t["t_decide_start"] < t["t_decide_end"]
        assert set(t) == {"t_pushed", "t_pulled", "t_filtered", "t_window", "t_decide_start", "t_decide_end"}


def test_nothing_is_fitted_and_decide_is_called_once_per_decision():
    class Spy:
        calls = 0

        def fit(self, *args, **kwargs):
            raise AssertionError("fit called in the replay")

        def decide(self, window):
            Spy.calls += 1
            return CLASSES[2]

    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", Spy().decide, 0.5)])
    replay.start_run({"h": probes(TEST_RUN, 0.5)})
    decisions = stream(replay, TEST_RUN)
    assert Spy.calls == len(decisions) > 0
    assert sum(d.kind == PROBE for d in decisions) == len(probes(TEST_RUN, 0.5))


# --- invalid use ------------------------------------------------------------------------------------------------------

def test_push_before_start_run_refused():
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[0], 0.5)])
    with pytest.raises(RuntimeError, match="start_run"):
        replay.push(np.zeros((N_EEG, 1)))


def test_capacity_must_hold_the_longest_window():
    with pytest.raises(ValueError, match="shorter than the longest window"):
        Replay(SOS, N_EEG, window_samples(3.0, SFREQ) - 1, [head("h", lambda win: CLASSES[0], 3.0)])


def test_probe_before_a_full_window_refused():
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: CLASSES[0], 1.0)])
    with pytest.raises(ValueError, match="before a full window"):
        replay.start_run({"h": [window_samples(1.0, SFREQ) - 2]})
    with pytest.raises(KeyError, match="no decision head"):
        replay.start_run({"other": [500]})


def test_label_without_a_command_refused():
    replay = Replay(SOS, N_EEG, CAPACITY, [head("h", lambda win: "unknown", 0.5)])
    replay.start_run()
    with pytest.raises(ValueError, match="no command for label"):
        stream(replay, TEST_RUN)


def test_head_and_replay_argument_checks():
    with pytest.raises(ValueError, match="window_samples >= 1"):
        DecisionHead("h", lambda w: 0, 0, STEP, COMMANDS)
    with pytest.raises(ValueError, match="step_samples >= 1"):
        DecisionHead("h", lambda w: 0, 10, 0, COMMANDS)
    with pytest.raises(ValueError, match="empty command table"):
        DecisionHead("h", lambda w: 0, 10, STEP, {})
    with pytest.raises(ValueError, match="no decision heads"):
        Replay(SOS, N_EEG, CAPACITY, [])
    with pytest.raises(ValueError, match="distinct names"):
        Replay(SOS, N_EEG, CAPACITY, [head("h", lambda w: 0, 0.5), head("h", lambda w: 0, 1.0)])


def test_window_end_samples():
    np.testing.assert_array_equal(window_end_samples([100, 300], start_offset_samples=625, window_samples=125),
                                  [100 + 625 + 124, 300 + 625 + 124])
