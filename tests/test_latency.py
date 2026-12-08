"""Tests for latency.py: timing loop, summary statistics and thread settings."""

import gc
import time

import numpy as np
import psutil
import pytest
import torch
from threadpoolctl import threadpool_info

from mi_latency.latency import NS_PER_MS, sleep_pause, spin_pause, summarize, thread_setting, thread_state, time_calls

WINDOWS = np.arange(5 * 2 * 3, dtype=float).reshape(5, 2, 3)   # 5 windows of 2 channels x 3 samples


def busy_wait(ns: int) -> None:
    end = time.perf_counter_ns() + ns
    while time.perf_counter_ns() < end:
        pass


class Recorder:
    def __init__(self) -> None:
        self.seen: list[int] = []

    def __call__(self, window: np.ndarray) -> int:
        index = next(i for i, w in enumerate(WINDOWS) if w is window or np.array_equal(w, window))
        self.seen.append(index)
        return 0


# --- time_calls --------------------------------------------------------------


def test_pause_runs_before_every_call_outside_the_timed_span():
    calls = []
    times = time_calls(lambda w: busy_wait(200_000), WINDOWS, [0, 1, 2], n_warmup=2, n_timed=4,
                       pause=lambda: (calls.append(1), busy_wait(3_000_000)))
    assert len(calls) == 6                              # warm-up calls are paced too
    assert np.all(times < 2_000_000)                    # the 3 ms pause is not in the timed durations


def test_sleep_and_spin_pauses_wait_at_least_the_given_time():
    for make in (sleep_pause, spin_pause):
        pause = make(0.005)
        start = time.perf_counter_ns()
        pause()
        assert time.perf_counter_ns() - start >= 5_000_000
        with pytest.raises(ValueError, match="positive"):
            make(0.0)


def test_calls_cycle_through_the_order_warmup_first():
    recorder = Recorder()
    times = time_calls(recorder, WINDOWS, order=[3, 1, 4], n_warmup=2, n_timed=5)
    assert recorder.seen == [3, 1, 4, 3, 1, 4, 3]       # 2 warm-up + 5 timed, cycling
    assert times.shape == (5,) and times.dtype == np.int64


def test_each_call_receives_one_whole_window():
    shapes = []
    time_calls(lambda w: shapes.append(w.shape), WINDOWS, order=range(5), n_warmup=1, n_timed=3)
    assert shapes == [WINDOWS.shape[1:]] * 4


def test_measures_a_known_duration():
    target_ns = 2_000_000                               # 2 ms
    times = time_calls(lambda w: busy_wait(target_ns), WINDOWS, order=range(5), n_warmup=0, n_timed=20)
    assert times.min() >= target_ns
    assert np.median(times) < 10 * target_ns            # loose: only checks that nothing large is added


def test_warmup_calls_are_discarded():
    slow_calls, slow_ns = 3, 20_000_000                 # the first calls are slow, like a first torch call
    count = {"n": 0}

    def decide(window):
        count["n"] += 1
        if count["n"] <= slow_calls:
            busy_wait(slow_ns)

    times = time_calls(decide, WINDOWS, order=range(5), n_warmup=slow_calls, n_timed=10)
    assert times.max() < slow_ns


def test_without_warmup_the_slow_first_call_is_timed():
    count = {"n": 0}

    def decide(window):
        count["n"] += 1
        if count["n"] == 1:
            busy_wait(20_000_000)

    times = time_calls(decide, WINDOWS, order=range(5), n_warmup=0, n_timed=3)
    assert times[0] >= 20_000_000 > times[1:].max()


def test_gc_is_off_during_the_loop_and_restored():
    states = []
    assert gc.isenabled()
    time_calls(lambda w: states.append(gc.isenabled()), WINDOWS, order=range(5), n_warmup=1, n_timed=2)
    assert states == [False, False, False]
    assert gc.isenabled()


def test_gc_restored_when_decide_raises():
    def decide(window):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        time_calls(decide, WINDOWS, order=range(5), n_warmup=0, n_timed=1)
    assert gc.isenabled()


def test_gc_left_off_if_it_was_off():
    gc.disable()
    try:
        time_calls(lambda w: None, WINDOWS, order=range(5), n_warmup=0, n_timed=1)
        assert not gc.isenabled()
    finally:
        gc.enable()


@pytest.mark.parametrize("n_warmup, n_timed", [(-1, 5), (0, 0), (2, -3)])
def test_rejects_bad_call_counts(n_warmup, n_timed):
    with pytest.raises(ValueError, match="n_warmup"):
        time_calls(lambda w: None, WINDOWS, order=range(5), n_warmup=n_warmup, n_timed=n_timed)


@pytest.mark.parametrize("order", [[], [0, 5], [-1, 2]])
def test_rejects_bad_order(order):
    with pytest.raises(ValueError):
        time_calls(lambda w: None, WINDOWS, order=order, n_warmup=0, n_timed=1)


# --- summarize ---------------------------------------------------------------


def test_summary_of_known_data():
    times_ns = np.arange(1, 101) * NS_PER_MS            # 1, 2, ..., 100 ms
    s = summarize(times_ns, [50, 95, 99])
    assert list(s) == ["n_timed", "min_ms", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "max_ms"]
    assert s["n_timed"] == 100
    assert (s["min_ms"], s["max_ms"], s["mean_ms"]) == (1.0, 100.0, 50.5)
    # numpy linear interpolation: position q/100 * (n - 1) between sorted values
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01)


def test_summary_is_order_independent():
    rng = np.random.default_rng(0)
    times = rng.integers(1, 10**7, size=200)
    assert summarize(times, [50, 99]) == summarize(rng.permutation(times), [50, 99])


def test_one_call_gives_that_value_everywhere():
    s = summarize([3_000_000], [50, 95, 99])
    assert {k: v for k, v in s.items() if k != "n_timed"} == dict.fromkeys(list(s)[1:], 3.0)


def test_fractional_percentile_key():
    assert "p99.9_ms" in summarize([1, 2, 3], [99.9])


@pytest.mark.parametrize("times", [[], [[1, 2], [3, 4]]])
def test_summary_rejects_empty_or_not_1d(times):
    with pytest.raises(ValueError, match="1-d"):
        summarize(times, [50])


def test_summary_rejects_negative_durations():
    with pytest.raises(ValueError, match="negative"):
        summarize([5, -1], [50])


@pytest.mark.parametrize("q", [-1, 100.5])
def test_summary_rejects_percentiles_outside_0_100(q):
    with pytest.raises(ValueError, match="percentiles"):
        summarize([1, 2], [50, q])


# --- thread_setting / thread_state -------------------------------------------


def pool_threads() -> set[int]:
    return {p["num_threads"] for p in threadpool_info()}


def test_single_thread_pinned_and_restored():
    before = (torch.get_num_threads(), psutil.Process().cpu_affinity(), pool_threads())
    cpu = before[1][-1]
    with thread_setting(1, cpu):
        assert torch.get_num_threads() == 1
        assert psutil.Process().cpu_affinity() == [cpu]
        assert pool_threads() == {1}
        state = thread_state()
        assert (state["torch_threads"], state["affinity"]) == (1, str(cpu))
        assert all(entry.endswith("=1") for entry in state["threadpools"].split(";"))
    assert (torch.get_num_threads(), psutil.Process().cpu_affinity(), pool_threads()) == before


def test_unpinned_keeps_the_affinity():
    affinity = psutil.Process().cpu_affinity()
    with thread_setting(2, None):
        assert torch.get_num_threads() == 2
        assert psutil.Process().cpu_affinity() == affinity


def test_settings_restored_when_the_block_raises():
    before = (torch.get_num_threads(), psutil.Process().cpu_affinity())
    with pytest.raises(RuntimeError):
        with thread_setting(1, before[1][0]):
            raise RuntimeError("boom")
    assert (torch.get_num_threads(), psutil.Process().cpu_affinity()) == before


def test_rejects_zero_threads():
    with pytest.raises(ValueError, match="thread"):
        with thread_setting(0, None):
            pass


def test_rejects_an_unavailable_cpu_and_changes_nothing():
    before = (torch.get_num_threads(), psutil.Process().cpu_affinity())
    with pytest.raises(ValueError, match="affinity"):
        with thread_setting(1, max(before[1]) + 1000):
            pass
    assert (torch.get_num_threads(), psutil.Process().cpu_affinity()) == before


def test_thread_state_lists_every_cpu_of_the_affinity():
    affinity = sorted(psutil.Process().cpu_affinity())
    assert thread_state()["affinity"] == ",".join(map(str, affinity))
