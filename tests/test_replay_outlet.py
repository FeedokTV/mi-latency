"""Tests for outlet pacing and logging with a fake clock."""

import numpy as np
import pylsl
import pytest

from mi_latency.replay.outlet import (chunk_starts, lsl_channel_format, nominal_times, pace, pacing_error,
                                      stream_samples, wait_until)

SFREQ = 250.0
MARGIN = 1e-3
TICK = 1e-6  # the fake clock advances this much per read, so a spin loop ends


class FakeClock:
    def __init__(self, start: float = 0.0, late: dict[int, float] | None = None):
        self.now, self.late, self.sleeps, self.reads = start, late or {}, [], 0

    def __call__(self) -> float:
        self.now += TICK
        self.reads += 1
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.now += seconds + self.late.get(len(self.sleeps), 0.0)
        self.sleeps.append(seconds)


class Pushes:
    def __init__(self):
        self.calls = []

    def __call__(self, sample, stamp, last):
        self.calls.append((np.array(sample), stamp, last))


def run_pace(n_samples: int, chunk: int, t0: float = 1.0, late=None):
    clock, push = FakeClock(late=late), Pushes()
    samples = stream_samples(np.arange(2.0 * n_samples).reshape(2, n_samples), index_channel=True)
    stamps = nominal_times(t0, n_samples, SFREQ)
    t_pushed, deadlines = pace(push, samples, stamps, chunk, clock, clock.sleep, MARGIN)
    return clock, push, stamps, t_pushed, deadlines


# --- pacing ------------------------------------------------------------------------------------------------------

def test_first_chunk_goes_at_t0_after_sleeping_until_the_margin():
    clock, push, stamps, t_pushed, deadlines = run_pace(n_samples=3, chunk=1, t0=1.0)
    assert deadlines[0] == stamps[0] == 1.0
    assert clock.sleeps[0] == pytest.approx(1.0 - MARGIN - TICK)  # slept until the margin, then spun
    assert 1.0 <= t_pushed[0] < 1.0 + 3 * TICK


def test_deadlines_are_absolute_so_a_late_chunk_does_not_shift_the_next_ones():
    late_s = 0.03  # the 4th sleep oversleeps by 30 ms: chunks 3.. are late until the schedule catches up
    clock, _, stamps, t_pushed, deadlines = run_pace(n_samples=40, chunk=1, late={3: late_s})
    np.testing.assert_array_equal(deadlines, 1.0 + np.arange(40) / SFREQ)  # never moved
    error = pacing_error(t_pushed, deadlines, 1)
    assert error[3] == pytest.approx(late_s - MARGIN, abs=1e-5)
    n_late = int(np.ceil((late_s - MARGIN) * SFREQ))  # chunks whose deadline passed during the oversleep
    assert (error[3:3 + n_late] > 2 * TICK).all()
    assert (np.abs(error[3 + n_late:]) < 5 * TICK).all()  # back on schedule: no accumulated drift
    assert (np.abs(error[:3]) < 5 * TICK).all()


def test_no_sleep_when_already_past_the_margin():
    clock = FakeClock(start=5.0)
    wait_until(deadline=5.0 + MARGIN / 2, clock=clock, sleep=clock.sleep, margin_s=MARGIN)
    assert clock.sleeps == [] and clock.now >= 5.0 + MARGIN / 2


def test_without_margin_the_sleep_reaches_the_deadline():
    clock = FakeClock()
    wait_until(deadline=2.0, clock=clock, sleep=clock.sleep, margin_s=0.0)
    assert clock.sleeps == [pytest.approx(2.0 - TICK)] and 2.0 <= clock.now < 2.0 + 3 * TICK


def test_negative_margin_refused():
    clock = FakeClock()
    with pytest.raises(ValueError, match="spin margin"):
        wait_until(1.0, clock, clock.sleep, -1e-3)


def test_stamps_are_the_nominal_times_and_samples_pushed_in_order():
    _, push, stamps, t_pushed, _ = run_pace(n_samples=10, chunk=1)
    assert [stamp for _, stamp, _ in push.calls] == list(stamps)
    np.testing.assert_array_equal([sample[-1] for sample, _, _ in push.calls], np.arange(10))  # index channel
    assert np.all(np.diff(t_pushed) > 0) and np.all(t_pushed >= stamps)


def test_chunks_of_several_samples_flush_on_the_last_sample_and_the_last_chunk_is_short():
    _, push, stamps, t_pushed, deadlines = run_pace(n_samples=10, chunk=4)
    np.testing.assert_array_equal(deadlines, stamps[[0, 4, 8]])
    assert [last for _, _, last in push.calls] == [n in (3, 7, 9) for n in range(10)]
    assert len(pacing_error(t_pushed, deadlines, 4)) == 3


def test_mismatched_stamps_refused():
    with pytest.raises(ValueError, match="stamps"):
        pace(Pushes(), np.zeros((3, 2)), np.zeros(2), 1, FakeClock(), FakeClock().sleep, MARGIN)


# --- log pieces --------------------------------------------------------------------------------------------------

def test_nominal_times():
    np.testing.assert_array_equal(nominal_times(10.0, 3, SFREQ), [10.0, 10.004, 10.008])
    for n, sfreq in ((0, SFREQ), (3, 0.0)):
        with pytest.raises(ValueError):
            nominal_times(0.0, n, sfreq)


def test_chunk_starts():
    np.testing.assert_array_equal(chunk_starts(10, 4), [0, 4, 8])
    np.testing.assert_array_equal(chunk_starts(3, 1), [0, 1, 2])
    np.testing.assert_array_equal(chunk_starts(3, 5), [0])
    for n, chunk in ((0, 1), (3, 0)):
        with pytest.raises(ValueError):
            chunk_starts(n, chunk)


def test_stream_samples_appends_the_index_channel_and_keeps_the_eeg_values():
    data = np.random.default_rng(0).standard_normal((22, 5)) * 1e-5
    with_index = stream_samples(data, index_channel=True)
    assert with_index.shape == (5, 23) and with_index.dtype == np.float64
    np.testing.assert_array_equal(with_index[:, :22], data.T)
    np.testing.assert_array_equal(with_index[:, 22], np.arange(5))
    np.testing.assert_array_equal(stream_samples(data, index_channel=False), data.T)
    for bad in (np.zeros(5), np.zeros((22, 0))):
        with pytest.raises(ValueError, match="channels x samples"):
            stream_samples(bad, True)


def test_pacing_error_needs_one_deadline_per_chunk():
    np.testing.assert_allclose(pacing_error(np.array([1.0, 1.1, 2.5]), np.array([1.0, 2.0]), 2), [0.0, 0.5])
    with pytest.raises(ValueError, match="deadlines"):
        pacing_error(np.zeros(4), np.zeros(3), 2)


def test_channel_format_names():
    assert lsl_channel_format("double64") == pylsl.cf_double64
    assert lsl_channel_format("string") == pylsl.cf_string
    with pytest.raises(ValueError, match="unknown LSL channel format"):
        lsl_channel_format("float128")
