"""ERD/ERS as percent change of band power: ERD% = (A - R) / R * 100, with A the trial-averaged power and R the
mean power in a reference interval before the cue. Induced power subtracts the trial average (evoked part) first.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import mne
import numpy as np
from scipy.ndimage import uniform_filter1d

from mi_latency.data import epoch_runs
from mi_latency.preprocessing import preprocess_raw


def time_mask(times: np.ndarray, start: float, end: float) -> np.ndarray:
    """Mask of `times` within [start, end]; raises if the window leaves the time axis (half-sample tolerance)."""
    if start > end:
        raise ValueError(f"window start {start} is after its end {end}")
    tolerance = (times[1] - times[0]) / 2 if times.size > 1 else 0.0
    if start < times[0] - tolerance or end > times[-1] + tolerance:
        raise ValueError(f"window [{start}, {end}] s is outside [{times[0]}, {times[-1]}] s")
    mask = (times >= start - tolerance) & (times <= end + tolerance)
    if not mask.any():
        raise ValueError(f"window [{start}, {end}] s contains no samples")
    return mask


def trial_averaged_power(epochs: np.ndarray) -> np.ndarray:
    """Mean over trials of the squared signal: trials x channels x times -> channels x times."""
    if epochs.ndim != 3 or epochs.shape[0] == 0:
        raise ValueError(f"expected a non-empty trials x channels x times array, got shape {epochs.shape}")
    return np.mean(epochs**2, axis=0)


def induced_power(epochs: np.ndarray) -> np.ndarray:
    trial_averaged_power(epochs)  # validates the shape
    return trial_averaged_power(epochs - epochs.mean(axis=0, keepdims=True))


def evoked_share(epochs: np.ndarray) -> np.ndarray:
    """Fraction of trial-averaged power that is phase-locked to the event (0..1)."""
    total = trial_averaged_power(epochs)
    return np.divide(total - induced_power(epochs), total, out=np.zeros_like(total), where=total > 0)


def odd_length(seconds: float, sfreq: float) -> int:
    """Samples closest to `seconds`, made odd so a moving average is exactly centered."""
    if seconds < 0:
        raise ValueError(f"duration must be >= 0, got {seconds}")
    n = max(1, round(seconds * sfreq))
    return n if n % 2 else n + 1


def smooth(x: np.ndarray, n_samples: int) -> np.ndarray:
    """Centered moving average along the last axis. Display only: it uses future samples."""
    if n_samples < 1 or n_samples % 2 == 0:
        raise ValueError(f"smoothing length must be an odd number >= 1, got {n_samples}")
    return uniform_filter1d(x, size=n_samples, axis=-1, mode="nearest")


def erd_percent(power: np.ndarray, times: np.ndarray, reference: tuple[float, float]) -> np.ndarray:
    reference_power = power[..., time_mask(times, *reference)].mean(axis=-1, keepdims=True)
    if np.any(reference_power <= 0):
        raise ValueError("reference power is zero; ERD% is undefined")
    return (power - reference_power) / reference_power * 100


def window_mean(x: np.ndarray, times: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return x[..., time_mask(times, *window)].mean(axis=-1)


def bootstrap_window_erd(
    epochs: np.ndarray,
    times: np.ndarray,
    reference: tuple[float, float],
    window: tuple[float, float],
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Window-mean ERD% (n_resamples x channels) over bootstrap resamples of the trials; reference recomputed."""
    if n_resamples < 1:
        raise ValueError(f"need at least one resample, got {n_resamples}")
    n_trials = epochs.shape[0]
    out = np.empty((n_resamples, epochs.shape[1]))
    for i in range(n_resamples):
        sample = epochs[rng.integers(0, n_trials, n_trials)]
        out[i] = window_mean(erd_percent(trial_averaged_power(sample), times, reference), times, window)
    return out


def percentile_interval(samples: np.ndarray, level_percent: float) -> tuple[float, float]:
    """Central percentile interval, e.g. 95 -> (2.5th, 97.5th percentile)."""
    if not 0 < level_percent < 100:
        raise ValueError(f"level must be in (0, 100), got {level_percent}")
    tail = (100 - level_percent) / 2
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


@dataclass
class SubjectERD:
    curves: dict[str, np.ndarray]  # class -> smoothed ERD% (channels x times)
    epochs: dict[str, np.ndarray]  # class -> band-passed signal (trials x channels x times)
    times: np.ndarray
    channels: list[str]
    n_trials: dict[str, int]


def compute_subject_erd(
    raws: list[mne.io.BaseRaw],
    event_id: Mapping[str, int],
    classes: list[str],
    channels: list[str],
    band_hz: tuple[float, float],
    filter_order: int,
    epoch_s: tuple[float, float],
    reference_s: tuple[float, float],
    smoothing_s: float,
) -> SubjectERD:
    """Smoothed ERD% per class for one subject, band-passed causally per continuous run."""
    stim = [raws[0].ch_names[i] for i in mne.pick_types(raws[0].info, stim=True)]
    runs = [preprocess_raw(raw.copy().pick(channels + stim), *band_hz, filter_order) for raw in raws]
    n_smooth = odd_length(smoothing_s, runs[0].info["sfreq"])
    curves, signals, n_trials = {}, {}, {}
    for name in classes:
        epochs = epoch_runs(runs, {name: event_id[name]}, *epoch_s)
        signals[name] = epochs.get_data()
        curves[name] = erd_percent(smooth(trial_averaged_power(signals[name]), n_smooth), epochs.times, reference_s)
        n_trials[name] = len(epochs)
    return SubjectERD(curves, signals, epochs.times, epochs.ch_names, n_trials)
