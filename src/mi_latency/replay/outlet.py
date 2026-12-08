"""Outlet process: streams one recorded run over LSL, each chunk at an absolute deadline (sleep, then spin), so a
late chunk does not shift the ones after it. The LSL stamp of sample n is its nominal time t0 + n / sfreq; an
optional index channel carries n so the consumer detects dropped or reordered samples."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pylsl

from mi_latency.replay.process import (RealtimeSettings, performance, pin_to_cpu, process_state, wait_for_departure,
                                       write_log)

Push = Callable[[np.ndarray, float, bool], None]  # (sample, stamp, last sample of its chunk)


@dataclass(frozen=True)
class OutletSpec:
    settings: RealtimeSettings
    data: np.ndarray  # channels x samples, volts
    sfreq: float
    log_path: Path


def lsl_channel_format(name: str) -> int:
    """The pylsl constant for a format name, e.g. 'double64' -> cf_double64."""
    if (value := getattr(pylsl, f"cf_{name}", None)) is None:
        raise ValueError(f"unknown LSL channel format {name!r}")
    return value


def stream_samples(data: np.ndarray, index_channel: bool) -> np.ndarray:
    """Samples x channels as pushed, plus the sample index as the last channel if asked."""
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"need channels x samples with at least one sample, got shape {data.shape}")
    samples = np.asarray(data, dtype=np.float64).T
    if index_channel:
        samples = np.column_stack([samples, np.arange(samples.shape[0], dtype=np.float64)])
    return np.ascontiguousarray(samples)


def nominal_times(t0: float, n_samples: int, sfreq: float) -> np.ndarray:
    if n_samples < 1 or sfreq <= 0:
        raise ValueError(f"need n_samples >= 1 and sfreq > 0, got {n_samples} and {sfreq}")
    return t0 + np.arange(n_samples) / sfreq


def chunk_starts(n_samples: int, chunk_samples: int) -> np.ndarray:
    if n_samples < 1 or chunk_samples < 1:
        raise ValueError(f"need n_samples >= 1 and chunk_samples >= 1, got {n_samples} and {chunk_samples}")
    return np.arange(0, n_samples, chunk_samples)


def wait_until(deadline: float, clock: Callable[[], float], sleep: Callable[[float], None], margin_s: float) -> None:
    """Sleep until `margin_s` before `deadline`, then spin on `clock` until it is reached."""
    if margin_s < 0:
        raise ValueError(f"spin margin must be >= 0, got {margin_s}")
    if (remaining := deadline - margin_s - clock()) > 0:
        sleep(remaining)
    while clock() < deadline:
        pass


def pace(push: Push, samples: np.ndarray, stamps: np.ndarray, chunk_samples: int, clock: Callable[[], float],
         sleep: Callable[[float], None], margin_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Push each chunk at the nominal time of its first sample. Returns (t_pushed per sample, deadline per chunk)."""
    if len(samples) != len(stamps):
        raise ValueError(f"{len(samples)} samples but {len(stamps)} stamps")
    starts = chunk_starts(len(samples), chunk_samples)
    deadlines = stamps[starts]
    t_pushed = np.full(len(samples), np.nan)
    for start, deadline in zip(starts.tolist(), deadlines):  # Python ints: pylsl wants a plain bool for pushthrough
        wait_until(deadline, clock, sleep, margin_s)
        stop = min(start + chunk_samples, len(samples))
        for n in range(start, stop):
            t_pushed[n] = clock()
            push(samples[n], stamps[n], n == stop - 1)
    return t_pushed, deadlines


def pacing_error(t_pushed: np.ndarray, deadlines: np.ndarray, chunk_samples: int) -> np.ndarray:
    """Per chunk: push time of its first sample minus its deadline, in seconds."""
    starts = chunk_starts(len(t_pushed), chunk_samples)
    if len(starts) != len(deadlines):
        raise ValueError(f"{len(starts)} chunks but {len(deadlines)} deadlines")
    return t_pushed[starts] - deadlines


def run_outlet(spec: OutletSpec) -> None:
    s = spec.settings
    pin_to_cpu(s.producer_cpu)
    state = process_state()
    samples = stream_samples(spec.data, s.index_channel)
    info = pylsl.StreamInfo(s.eeg.name, s.eeg.type, samples.shape[1], spec.sfreq, lsl_channel_format(s.channel_format),
                            s.eeg.source_id)
    outlet = pylsl.StreamOutlet(info, chunk_size=s.chunk_samples, max_buffered=s.outlet_max_buffered_s)
    if not outlet.wait_for_consumers(s.handshake_timeout_s):
        raise RuntimeError(f"outlet: no consumer connected within {s.handshake_timeout_s} s")
    t0 = pylsl.local_clock() + s.lead_s
    stamps = nominal_times(t0, len(samples), spec.sfreq)

    def push(sample: np.ndarray, stamp: float, last: bool) -> None:
        outlet.push_sample(sample, stamp, last)

    with performance(s.record_performance, s.producer_cpu) as reading:
        t_pushed, deadlines = pace(push, samples, stamps, s.chunk_samples, pylsl.local_clock, time.sleep,
                                   s.spin_margin_s)
    consumer_left = wait_for_departure(outlet.have_consumers, s.handshake_timeout_s, s.poll_interval_s)
    write_log(spec.log_path, {"stamp": stamps, "t_pushed": t_pushed, "deadline": deadlines},
              state | reading | {"t0": t0, "n_samples": len(samples), "chunk_samples": s.chunk_samples,
                                 "consumer_left": consumer_left})
