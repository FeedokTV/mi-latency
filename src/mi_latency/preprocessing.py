"""Causal band-pass filtering, channel selection and EOG regression.

`filter_continuous` (offline) and `StreamingBandpass` (replay) give identical output. Output at sample k depends
only on samples 0..k, as the BCI IV 2a rules require (desc_2a.pdf).
"""

from collections.abc import Mapping, Sequence

import mne
import numpy as np
from scipy import signal

_GROUP_DELAY_GRID_POINTS = 8192


def design_bandpass(low_hz: float, high_hz: float, order: int, sfreq: float) -> np.ndarray:
    """Butterworth band-pass as second-order sections; `order` is scipy's N (band-pass order 2N)."""
    if not 0 < low_hz < high_hz < sfreq / 2:
        raise ValueError(f"need 0 < low < high < Nyquist ({sfreq / 2} Hz), got [{low_hz}, {high_hz}]")
    if order < 1:
        raise ValueError(f"filter order must be >= 1, got {order}")
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", output="sos", fs=sfreq)


def _initial_state(sos: np.ndarray, first_sample: np.ndarray) -> np.ndarray:
    """Steady state for a constant input equal to the first sample (causal; removes the DC-offset transient)."""
    return signal.sosfilt_zi(sos)[:, np.newaxis, :] * first_sample[np.newaxis, :, np.newaxis]


def _check_finite(data: np.ndarray) -> None:
    # A NaN would propagate through the recursive filter for the rest of the run.
    if not np.all(np.isfinite(data)):
        raise ValueError("data contain NaN or inf")


def filter_continuous(data: np.ndarray, sos: np.ndarray) -> np.ndarray:
    _check_finite(data)
    if data.shape[1] == 0:
        return data.copy()
    filtered, _ = signal.sosfilt(sos, data, axis=1, zi=_initial_state(sos, data[:, 0]))
    return filtered


class StreamingBandpass:
    """Chunk-by-chunk version of `filter_continuous`; keeps the filter state between chunks."""

    def __init__(self, sos: np.ndarray):
        self.sos = sos
        self._state: np.ndarray | None = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        _check_finite(chunk)
        if chunk.shape[1] == 0:
            return chunk.copy()
        if self._state is None:
            self._state = _initial_state(self.sos, chunk[:, 0])
        elif self._state.shape[1] != chunk.shape[0]:
            raise ValueError(f"chunk has {chunk.shape[0]} channels, stream has {self._state.shape[1]}")
        filtered, self._state = signal.sosfilt(self.sos, chunk, axis=1, zi=self._state)
        return filtered

    def reset(self) -> None:
        self._state = None


def group_delay_s(sos: np.ndarray, sfreq: float, freqs_hz: np.ndarray) -> np.ndarray:
    """Group delay in seconds at `freqs_hz`, from the unwrapped phase response."""
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    if np.any(freqs_hz < 0) or np.any(freqs_hz > sfreq / 2):
        raise ValueError(f"frequencies must be within [0, {sfreq / 2}] Hz")
    grid, response = signal.freqz_sos(sos, worN=_GROUP_DELAY_GRID_POINTS, fs=sfreq)
    phase = np.unwrap(np.angle(response))
    delay = -np.gradient(phase, 2 * np.pi * grid)
    return np.interp(freqs_hz, grid, delay)


def select_channels(raw: mne.io.BaseRaw, ch_type: str = "eeg") -> mne.io.BaseRaw:
    """Copy with only `ch_type` and stim channels."""
    return raw.copy().pick([ch_type, "stim"])


def bandpass_raw(raw: mne.io.BaseRaw, sos: np.ndarray, ch_type: str = "eeg") -> mne.io.BaseRaw:
    """Copy with `ch_type` channels causally band-passed; other channels untouched."""
    return raw.copy().apply_function(lambda data: filter_continuous(data, sos), picks=ch_type, channel_wise=False)


def preprocess_raw(raw: mne.io.BaseRaw, low_hz: float, high_hz: float, order: int,
                   ch_type: str = "eeg") -> mne.io.BaseRaw:
    sos = design_bandpass(low_hz, high_hz, order, raw.info["sfreq"])
    return bandpass_raw(select_channels(raw, ch_type), sos, ch_type)


# --- EOG regression (sensitivity analysis only) ---

Derivations = Mapping[str, Sequence[str]]  # name -> (anode, cathode)


def bipolar_eog(raw: mne.io.BaseRaw, derivations: Derivations) -> np.ndarray:
    return np.vstack([raw.get_data(picks=[anode]) - raw.get_data(picks=[cathode])
                      for anode, cathode in derivations.values()])


def fit_eog_regression(calibration: mne.io.BaseRaw, derivations: Derivations) -> np.ndarray:
    """EOG -> EEG coefficients (EEG channels x derivations) by least squares on mean-removed signals (Schlögl et al.
    2007). Same estimate as `mne.preprocessing.EOGRegression.fit`, which requires an average reference."""
    eeg = calibration.get_data(picks="eeg")
    eog = bipolar_eog(calibration, derivations)
    if np.linalg.matrix_rank(eog - eog.mean(axis=1, keepdims=True)) < len(derivations):
        raise ValueError("bipolar EOG is rank-deficient (e.g. a flat or duplicated channel); coefficients undefined")
    eeg = eeg - eeg.mean(axis=1, keepdims=True)
    eog = eog - eog.mean(axis=1, keepdims=True)
    coef_t, *_ = np.linalg.lstsq(eog.T, eeg.T, rcond=None)
    return coef_t.T


def apply_eog_regression(raw: mne.io.BaseRaw, coef: np.ndarray, derivations: Derivations) -> mne.io.BaseRaw:
    """Copy with EEG - coef @ bipolar EOG, sample by sample (causal, unlike `EOGRegression.apply`, which also
    subtracts the run mean; the constant difference is removed by the band-pass)."""
    n_eeg = len(mne.pick_types(raw.info, eeg=True))
    if coef.shape != (n_eeg, len(derivations)):
        raise ValueError(f"coefficients have shape {coef.shape}, need ({n_eeg}, {len(derivations)})")
    eog = bipolar_eog(raw, derivations)
    return raw.copy().apply_function(lambda eeg: eeg - coef @ eog, picks="eeg", channel_wise=False)
