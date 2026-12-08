"""Tests for the real-time consumer and actuator stub over a fake transport."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import window_samples
from mi_latency.preprocessing import design_bandpass
from mi_latency.replay.actuator import receive
from mi_latency.replay.inlet import (DECISION_STAMPS, ConsumerSpec, DecisionLog, StreamError, build_replay,
                                     check_index, consume, max_decisions)
from mi_latency.replay.outlet import nominal_times, stream_samples
from mi_latency.replay.pipeline import Decision, DecisionHead, Replay, TICK
from mi_latency.replay.process import RealtimeSettings

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
CLASSICAL_CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
SETTINGS = RealtimeSettings.from_config(REPLAY_CONFIG)
SFREQ, N_EEG, STEP, N_SAMPLES = 250.0, 6, 25, 1000
WINDOW = window_samples(0.5, SFREQ)
COMMANDS = REPLAY_CONFIG["replay"]["commands"]
CLASSES = list(COMMANDS)
END = REPLAY_CONFIG["realtime"]["end_command"]
SOS = design_bandpass(*CLASSICAL_CONFIG["preprocessing"]["band_hz"], CLASSICAL_CONFIG["preprocessing"]["filter_order"], SFREQ)
DATA = np.random.default_rng(3).standard_normal((N_EEG, N_SAMPLES)) * 1e-5
T0 = 100.0


def by_content(window: np.ndarray) -> str:
    return CLASSES[int(abs(window[:, -3:].sum()) * 1e7) % len(CLASSES)]


def fresh_replay(decide=by_content, clock=None) -> Replay:
    head = DecisionHead("h", decide, WINDOW, STEP, COMMANDS)
    replay = Replay(SOS, N_EEG, 1000, [head], **({"clock": clock} if clock else {}))
    replay.start_run()
    return replay


class Clock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        self.now += 1e-6
        return self.now


class FakeInlet:
    def __init__(self, items):
        self.items, self.timeouts = list(items), []

    def pull_sample(self, timeout):
        self.timeouts.append(timeout)
        return self.items.pop(0) if self.items else (None, None)


class FakeCommands:
    def __init__(self):
        self.pushed = []

    def push_sample(self, x, timestamp):
        self.pushed.append((x[0], timestamp))


def stream_items(data=DATA, index_channel=True):
    samples = stream_samples(data, index_channel)
    return [(list(row), stamp) for row, stamp in zip(samples, nominal_times(T0, len(samples), SFREQ))]


def run_consume(items, n_samples=N_SAMPLES, index_channel=True, replay=None, clock=None):
    inlet, commands, clock = FakeInlet(items), FakeCommands(), clock or Clock()
    replay = replay or fresh_replay(clock=clock)
    log, received, timed_out = consume(inlet, replay, commands, n_samples, N_EEG, index_channel, clock,
                                       first_timeout_s=3.0, pull_timeout_s=1.0, end_command=END)
    return log, received, timed_out, inlet, commands


# --- consumer ------------------------------------------------------------------------------------------------------

def test_stamps_in_pipeline_order_for_every_decision():
    log, received, timed_out, _, commands = run_consume(stream_items())
    arrays = log.arrays()
    assert received == N_SAMPLES and not timed_out
    n = len(arrays["end_sample"])
    assert n == (N_SAMPLES - WINDOW) // STEP + 1 > 0
    stamps = np.stack([arrays[key] for key in DECISION_STAMPS])
    assert (np.diff(stamps, axis=0) >= 0).all()  # t_nominal <= t_pulled <= ... <= t_command_pushed
    assert (np.diff(stamps[1:], axis=0) > 0).all()  # strictly after the nominal stamp, every stage on the clock


def test_the_lsl_stamp_is_t_nominal_and_the_command_goes_out_with_its_stamp():
    log, _, _, _, commands = run_consume(stream_items())
    arrays = log.arrays()
    np.testing.assert_array_equal(arrays["t_nominal"], T0 + arrays["end_sample"] / SFREQ)
    sent = commands.pushed[:-1]
    assert [c for c, _ in sent] == list(arrays["command"])
    np.testing.assert_array_equal([t for _, t in sent], arrays["t_command_pushed"])
    assert all(COMMANDS[label] == command for label, command in zip(arrays["y_pred"], arrays["command"]))


def test_labels_equal_the_fast_mode_on_the_same_data():
    log, _, _, _, _ = run_consume(stream_items())
    fast = fresh_replay()
    decisions = [d for j in range(N_SAMPLES) for d in fast.push(DATA[:, j:j + 1])]
    arrays = log.arrays()
    assert [d.end_sample for d in decisions] == list(arrays["end_sample"])
    assert [d.label for d in decisions] == list(arrays["y_pred"])
    assert all(d.kind == TICK for d in decisions)


def test_end_command_is_pushed_last():
    _, _, _, _, commands = run_consume(stream_items())
    assert commands.pushed[-1][0] == END
    assert [c for c, _ in commands.pushed].count(END) == 1


def test_a_dropped_sample_is_caught_at_the_sample_with_its_index():
    items = stream_items()
    del items[300]
    with pytest.raises(StreamError, match="sample index 301 arrived where 300 was expected: dropped") as info:
        run_consume(items)
    assert info.value.n_received == 300
    assert info.value.log.arrays()["end_sample"].max() < 300  # decisions up to the drop are kept


def test_a_repeated_or_reordered_sample_is_caught():
    items = stream_items()
    items.insert(300, items[299])
    with pytest.raises(StreamError, match="sample index 299 arrived where 300 was expected: a reordered"):
        run_consume(items)
    swapped = stream_items()
    swapped[300], swapped[301] = swapped[301], swapped[300]
    with pytest.raises(StreamError, match="arrived where 300 was expected"):
        run_consume(swapped)


def test_end_command_is_pushed_even_when_the_stream_breaks():
    items = stream_items()
    del items[50]
    commands = FakeCommands()
    with pytest.raises(StreamError):
        consume(FakeInlet(items), fresh_replay(), commands, N_SAMPLES, N_EEG, True, Clock(), 3.0, 1.0, END)
    assert commands.pushed[-1][0] == END


def test_without_the_index_channel_a_drop_shows_only_in_the_count():
    items = stream_items(index_channel=False)
    del items[300]
    _, received, timed_out, _, _ = run_consume(items, index_channel=False)
    assert received == N_SAMPLES - 1 and timed_out


def test_stops_after_n_samples_and_leaves_the_rest():
    log, received, timed_out, inlet, _ = run_consume(stream_items(), n_samples=400)
    assert received == 400 and not timed_out and len(inlet.items) == N_SAMPLES - 400
    assert log.arrays()["end_sample"].max() == 399


def test_stops_on_a_pull_timeout_and_reports_how_many_arrived():
    log, received, timed_out, inlet, commands = run_consume(stream_items()[:600])
    assert received == 600 and timed_out
    assert inlet.timeouts[0] == 3.0 and set(inlet.timeouts[1:]) == {1.0}  # the first pull waits for the lead
    assert commands.pushed[-1][0] == END


def test_a_sample_of_the_wrong_width_is_refused():
    items = stream_items(index_channel=False)
    with pytest.raises(StreamError, match="7 values"):
        run_consume([(row + [0.0], stamp) for row, stamp in items], index_channel=False)


def test_the_consumer_runs_exactly_one_head():
    two = Replay(SOS, N_EEG, 1000, [DecisionHead("a", by_content, WINDOW, STEP, COMMANDS),
                                    DecisionHead("b", by_content, WINDOW, STEP, COMMANDS)])
    two.start_run()
    with pytest.raises(ValueError, match="one decision head"):
        consume(FakeInlet([]), two, FakeCommands(), N_SAMPLES, N_EEG, True, Clock(), 3.0, 1.0, END)


def test_build_replay_from_a_model_never_fits():
    class Spy(BaseEstimator):
        def __init__(self):
            self.classes_ = np.array(CLASSES)  # fitted, as far as sklearn can tell

        def fit(self, *args, **kwargs):
            raise AssertionError("fit called in the replay")

        def decide(self, window):
            return CLASSES[1]

    spec = ConsumerSpec(settings=SETTINGS, manifest=REPO_ROOT, subject=1, decoder="spy", window_s=0.5,
                        window_samples=WINDOW, step_samples=STEP, commands=COMMANDS, sos=SOS, n_channels=N_EEG,
                        capacity=1000, n_samples=N_SAMPLES, log_path=REPO_ROOT)
    replay = build_replay(Spy(), spec, Clock())
    assert replay.n_received == 0 and replay.heads[0].name == "spy@0.5"
    log, _, _, _, _ = run_consume(stream_items(), replay=replay)
    assert set(log.arrays()["y_pred"]) == {CLASSES[1]}


# --- log and index helpers ---------------------------------------------------------------------------------------

def test_log_is_preallocated_from_the_step_and_refuses_overflow():
    assert max_decisions(1000, 25) == 41 and max_decisions(0, 25) == 1 and max_decisions(24, 25) == 1
    for n, step in ((-1, 25), (10, 0)):
        with pytest.raises(ValueError):
            max_decisions(n, step)
    log = DecisionLog(capacity=1, text_width=10)
    decision = Decision("h", TICK, 24, "feet", "arm_down", {key: 1.0 for key in DECISION_STAMPS[:-1]})
    log.add(decision, 2.0)
    with pytest.raises(RuntimeError, match="log full"):
        log.add(decision, 3.0)
    arrays = log.arrays()
    assert arrays["y_pred"][0] == "feet" and arrays["t_command_pushed"][0] == 2.0 and arrays["end_sample"][0] == 24
    with pytest.raises(ValueError):
        DecisionLog(capacity=0, text_width=10)


def test_an_empty_log_has_empty_columns():
    arrays = DecisionLog(capacity=5, text_width=3).arrays()
    assert set(arrays) == {"end_sample", "y_pred", "command", *DECISION_STAMPS}
    assert all(len(v) == 0 for v in arrays.values())


def test_check_index():
    check_index(5.0, 5)
    with pytest.raises(ValueError, match="dropped"):
        check_index(7.0, 5)
    with pytest.raises(ValueError, match="reordered or repeated"):
        check_index(4.0, 5)


# --- actuator stub -------------------------------------------------------------------------------------------------

def test_stub_logs_every_command_until_the_end_command():
    sent = [(["arm_left"], 1.5), (["arm_up"], 1.6), ([END], 1.7), (["arm_down"], 1.8)]
    inlet, clock = FakeInlet(sent), Clock(start=2.0)
    arrays, ended = receive(inlet, clock, 60.0, END, list(COMMANDS.values()), max_commands=5)
    assert ended and list(arrays["command"]) == ["arm_left", "arm_up"]
    np.testing.assert_array_equal(arrays["t_command_pushed"], [1.5, 1.6])
    assert (arrays["t_command_received"] > 2.0).all() and len(inlet.items) == 1  # stops at the end command


def test_stub_stops_on_a_timeout_without_the_end_command():
    arrays, ended = receive(FakeInlet([(["arm_left"], 1.0)]), Clock(), 60.0, END, list(COMMANDS.values()), 5)
    assert not ended and list(arrays["command"]) == ["arm_left"]


def test_stub_refuses_unknown_commands_and_overflow():
    with pytest.raises(ValueError, match="unknown command"):
        receive(FakeInlet([(["fly"], 1.0)]), Clock(), 1.0, END, list(COMMANDS.values()), 5)
    with pytest.raises(RuntimeError, match="more than 1 commands"):
        receive(FakeInlet([(["arm_up"], 1.0)] * 2), Clock(), 1.0, END, list(COMMANDS.values()), 1)
    with pytest.raises(ValueError, match="end command"):
        receive(FakeInlet([]), Clock(), 1.0, "arm_up", list(COMMANDS.values()), 1)
    with pytest.raises(ValueError, match="max_commands"):
        receive(FakeInlet([]), Clock(), 1.0, END, list(COMMANDS.values()), -1)


def test_stub_with_no_commands_before_the_end():
    arrays, ended = receive(FakeInlet([([END], 1.0)]), Clock(), 1.0, END, list(COMMANDS.values()), 0)
    assert ended and len(arrays["command"]) == 0
