import mne
import numpy as np
import pytest
from scipy import signal

from mi_latency.preprocessing import (
    StreamingBandpass,
    bandpass_raw,
    design_bandpass,
    filter_continuous,
    group_delay_s,
    preprocess_raw,
    select_channels,
)
from mi_latency.scripts.filter_delay import passband_freqs

SFREQ = 250.0
LOW, HIGH, ORDER = 8.0, 30.0, 4
N_CHANNELS, N_SAMPLES = 3, 2000
RNG_SEED = 0


@pytest.fixture
def sos():
    return design_bandpass(LOW, HIGH, ORDER, SFREQ)


@pytest.fixture
def noise():
    return np.random.default_rng(RNG_SEED).standard_normal((N_CHANNELS, N_SAMPLES))


def sine(freq_hz: float, n: int = N_SAMPLES) -> np.ndarray:
    return np.sin(2 * np.pi * freq_hz * np.arange(n) / SFREQ)[np.newaxis, :]


def steady_gain(sos: np.ndarray, freq_hz: float) -> float:
    x = sine(freq_hz)
    y = filter_continuous(x, sos)
    half = N_SAMPLES // 2
    return float(np.std(y[0, half:]) / np.std(x[0, half:]))


# --- design ------------------------------------------------------------------


def test_design_returns_stable_sections(sos):
    assert sos.shape == (ORDER, 6)  # band-pass of order 2N = N second-order sections
    poles = np.concatenate([np.roots(section[3:]) for section in sos])
    assert np.all(np.abs(poles) < 1)


@pytest.mark.parametrize(
    ("low", "high", "order"),
    [(0.0, 30.0, 4), (-1.0, 30.0, 4), (30.0, 8.0, 4), (8.0, 8.0, 4), (8.0, 125.0, 4), (8.0, 200.0, 4), (8.0, 30.0, 0)],
)
def test_design_rejects_bad_parameters(low, high, order):
    with pytest.raises(ValueError):
        design_bandpass(low, high, order, SFREQ)


# --- frequency response ------------------------------------------------------


@pytest.mark.parametrize("freq", [12.0, 20.0])
def test_passband_gain_near_one(sos, freq):
    assert steady_gain(sos, freq) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("freq", [LOW, HIGH])
def test_band_edges_are_minus_3_db(sos, freq):
    assert steady_gain(sos, freq) == pytest.approx(1 / np.sqrt(2), abs=0.03)


@pytest.mark.parametrize("freq", [1.0, 2.0, 50.0, 80.0])
def test_stopband_attenuated(sos, freq):
    assert steady_gain(sos, freq) < 0.05


def test_constant_offset_gives_no_output(sos):
    y = filter_continuous(np.full((2, 500), 50e-6), sos)
    assert np.allclose(y, 0.0, atol=1e-12)


# --- causality ---------------------------------------------------------------


@pytest.mark.parametrize("cut", [1, 100, 1000, N_SAMPLES - 1])
def test_changing_future_samples_does_not_change_past_output(sos, noise, cut):
    future_changed = noise.copy()
    future_changed[:, cut:] = np.random.default_rng(RNG_SEED + 1).standard_normal((N_CHANNELS, N_SAMPLES - cut))
    np.testing.assert_array_equal(filter_continuous(noise, sos)[:, :cut], filter_continuous(future_changed, sos)[:, :cut])


def test_impulse_response_is_zero_before_impulse(sos):
    impulse = np.zeros((1, 400))
    impulse[0, 200] = 1.0
    y = filter_continuous(impulse, sos)
    assert np.all(y[0, :200] == 0.0)
    assert np.any(y[0, 200:] != 0.0)


def test_differs_from_zero_phase_filtering(sos, noise):
    assert not np.allclose(filter_continuous(noise, sos), signal.sosfiltfilt(sos, noise, axis=1))


# --- streaming == offline ----------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 7, 25, 250, N_SAMPLES])
def test_streaming_matches_offline(sos, noise, chunk):
    stream = StreamingBandpass(sos)
    streamed = np.hstack([stream.process(noise[:, i : i + chunk]) for i in range(0, N_SAMPLES, chunk)])
    np.testing.assert_allclose(streamed, filter_continuous(noise, sos), rtol=0, atol=1e-12)


def test_streaming_irregular_chunks_and_empty_chunks(sos, noise):
    bounds = [0, 0, 3, 3, 120, 121, 900, N_SAMPLES]
    stream = StreamingBandpass(sos)
    streamed = np.hstack([stream.process(noise[:, a:b]) for a, b in zip(bounds[:-1], bounds[1:])])
    np.testing.assert_allclose(streamed, filter_continuous(noise, sos), rtol=0, atol=1e-12)


def test_streaming_reset_starts_fresh(sos, noise):
    stream = StreamingBandpass(sos)
    stream.process(noise[:, :500])
    stream.reset()
    np.testing.assert_allclose(stream.process(noise[:, 500:]), filter_continuous(noise[:, 500:], sos), atol=1e-12)


def test_streaming_rejects_channel_change(sos, noise):
    stream = StreamingBandpass(sos)
    stream.process(noise[:, :10])
    with pytest.raises(ValueError, match="channels"):
        stream.process(noise[:2, 10:20])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_rejected(sos, noise, bad):
    noise[1, 50] = bad
    with pytest.raises(ValueError, match="NaN"):
        filter_continuous(noise, sos)
    with pytest.raises(ValueError, match="NaN"):
        StreamingBandpass(sos).process(noise)


def test_empty_input(sos):
    assert filter_continuous(np.zeros((3, 0)), sos).shape == (3, 0)


# --- group delay -------------------------------------------------------------


def test_group_delay_of_pure_one_sample_delay():
    delay_section = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]])  # H(z) = z^-1
    assert np.allclose(group_delay_s(delay_section, SFREQ, [5.0, 20.0, 100.0]), 1 / SFREQ)


def test_group_delay_matches_scipy_transfer_function(sos):
    freqs = np.arange(9.0, 30.0)
    b, a = signal.sos2tf(sos)
    _, expected_samples = signal.group_delay((b, a), w=freqs, fs=SFREQ)
    np.testing.assert_allclose(group_delay_s(sos, SFREQ, freqs), expected_samples / SFREQ, rtol=1e-3)


def test_group_delay_matches_time_shift_of_narrowband_burst(sos):
    t = np.arange(4000) / SFREQ
    center = 8.0
    envelope = np.exp(-0.5 * ((t - center) / 0.5) ** 2)
    y = filter_continuous((envelope * np.sin(2 * np.pi * 15 * t))[np.newaxis, :], sos)[0]
    out_envelope = np.abs(signal.hilbert(y))
    measured = t[np.argmax(out_envelope)] - center
    assert measured == pytest.approx(group_delay_s(sos, SFREQ, [15.0])[0], abs=2 / SFREQ)


def test_group_delay_rejects_out_of_range(sos):
    with pytest.raises(ValueError):
        group_delay_s(sos, SFREQ, [-1.0])
    with pytest.raises(ValueError):
        group_delay_s(sos, SFREQ, [SFREQ])


def test_higher_order_has_longer_delay():
    low = design_bandpass(LOW, HIGH, 2, SFREQ)
    high = design_bandpass(LOW, HIGH, 6, SFREQ)
    assert group_delay_s(high, SFREQ, [15.0])[0] > group_delay_s(low, SFREQ, [15.0])[0]


# --- raw helpers -------------------------------------------------------------


def make_raw() -> mne.io.RawArray:
    rng = np.random.default_rng(RNG_SEED)
    data = rng.standard_normal((4, N_SAMPLES)) * 1e-5
    data[3] = 0
    data[3, 500] = 1
    info = mne.create_info(["C3", "C4", "EOG1", "STI"], SFREQ, ch_types=["eeg", "eeg", "eog", "stim"])
    return mne.io.RawArray(data, info, verbose=False)


def test_select_channels_drops_eog_keeps_stim():
    raw = make_raw()
    selected = select_channels(raw)
    assert selected.ch_names == ["C3", "C4", "STI"]
    assert raw.ch_names == ["C3", "C4", "EOG1", "STI"]  # input untouched


def test_bandpass_raw_filters_eeg_only(sos):
    raw = make_raw()
    filtered = bandpass_raw(raw, sos)
    np.testing.assert_allclose(filtered.get_data(picks="eeg"), filter_continuous(raw.get_data(picks="eeg"), sos))
    np.testing.assert_array_equal(filtered.get_data(picks=["EOG1", "STI"]), raw.get_data(picks=["EOG1", "STI"]))
    assert not np.allclose(raw.get_data(picks="eeg"), filtered.get_data(picks="eeg"))  # input untouched


def test_preprocess_raw_keeps_events():
    raw = make_raw()
    out = preprocess_raw(raw, LOW, HIGH, ORDER)
    assert out.ch_names == ["C3", "C4", "STI"]
    np.testing.assert_array_equal(mne.find_events(out, verbose=False), mne.find_events(raw, verbose=False))


def test_select_channels_eog_for_the_confound_check():
    assert select_channels(make_raw(), "eog").ch_names == ["EOG1", "STI"]


def test_preprocess_raw_eog_filters_eog_and_keeps_events(sos):
    raw = make_raw()
    raw._data[2] = np.random.default_rng(RNG_SEED + 1).standard_normal(N_SAMPLES)
    out = preprocess_raw(raw, LOW, HIGH, ORDER, ch_type="eog")
    assert out.ch_names == ["EOG1", "STI"]
    np.testing.assert_allclose(out.get_data(picks="eog"), filter_continuous(raw.get_data(picks="eog"), sos))
    np.testing.assert_array_equal(mne.find_events(out, verbose=False), mne.find_events(raw, verbose=False))


def test_preprocess_raw_rejects_missing_channel_type():
    raw = make_raw().pick(["C3", "STI"])
    with pytest.raises(ValueError):
        preprocess_raw(raw, LOW, HIGH, ORDER, ch_type="eog")


# --- filter_delay script -----------------------------------------------------


def test_passband_freqs_include_both_edges():
    np.testing.assert_allclose(passband_freqs(8, 12, 1), [8, 9, 10, 11, 12])


def test_passband_freqs_step_not_dividing_band():
    np.testing.assert_allclose(passband_freqs(8, 10, 1.5), [8, 9.5, 10])


@pytest.mark.parametrize("step", [0, -1])
def test_passband_freqs_rejects_bad_step(step):
    with pytest.raises(ValueError):
        passband_freqs(8, 30, step)
