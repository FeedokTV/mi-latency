import mne
import numpy as np
import pytest

from mi_latency.erd import (
    bootstrap_window_erd,
    compute_subject_erd,
    erd_percent,
    evoked_share,
    induced_power,
    odd_length,
    percentile_interval,
    smooth,
    time_mask,
    trial_averaged_power,
    window_mean,
)
from mi_latency.scripts.plot_erd_map import frequency_bands

TIMES = np.arange(0, 7, 0.004)  # 250 Hz, 0..7 s
REFERENCE = (0.5, 1.5)


# --- time_mask ---------------------------------------------------------------


def test_time_mask_includes_edges():
    times = np.array([0.0, 0.5, 1.0, 1.5])
    assert time_mask(times, 0.5, 1.0).tolist() == [False, True, True, False]


def test_time_mask_single_point():
    assert time_mask(np.array([0.0, 1.0]), 1.0, 1.0).tolist() == [False, True]


@pytest.mark.parametrize(("start", "end"), [(8.0, 9.0), (-2.0, -1.0)])
def test_time_mask_outside_raises(start, end):
    with pytest.raises(ValueError, match="outside"):
        time_mask(TIMES, start, end)


def test_time_mask_reversed_raises():
    with pytest.raises(ValueError, match="after its end"):
        time_mask(TIMES, 2.0, 1.0)


# --- trial_averaged_power ----------------------------------------------------


def test_trial_averaged_power_is_mean_square():
    epochs = np.array([[[1.0, -2.0]], [[3.0, 0.0]]])  # 2 trials, 1 channel, 2 samples
    np.testing.assert_allclose(trial_averaged_power(epochs), [[5.0, 2.0]])


@pytest.mark.parametrize("shape", [(0, 2, 10), (2, 10), (10,)])
def test_trial_averaged_power_rejects_bad_shape(shape):
    with pytest.raises(ValueError):
        trial_averaged_power(np.zeros(shape))


# --- smooth ------------------------------------------------------------------


def test_smooth_constant_unchanged():
    np.testing.assert_allclose(smooth(np.full((2, 50), 3.0), 9), 3.0)


def test_smooth_length_one_is_identity():
    x = np.random.default_rng(0).standard_normal((2, 50))
    np.testing.assert_allclose(smooth(x, 1), x)


def test_smooth_is_centered():
    """A centered average of a symmetric bump keeps its peak in place (no lag)."""
    x = np.exp(-0.5 * ((np.arange(101) - 50) / 5.0) ** 2)
    y = smooth(x, 11)
    assert int(np.argmax(y)) == 50
    np.testing.assert_allclose(y, y[::-1], rtol=0, atol=1e-12)


def test_smooth_rejects_zero_length():
    with pytest.raises(ValueError):
        smooth(np.ones(10), 0)


# --- erd_percent -------------------------------------------------------------


def test_erd_percent_known_drop_and_rebound():
    power = np.ones((1, TIMES.size))
    power[0, TIMES >= 3.0] = 0.6   # 40 % decrease = ERD
    power[0, TIMES >= 6.0] = 1.25  # 25 % increase = ERS
    erd = erd_percent(power, TIMES, REFERENCE)
    assert window_mean(erd, TIMES, (0.5, 1.5))[0] == pytest.approx(0.0)
    assert window_mean(erd, TIMES, (3.5, 5.5))[0] == pytest.approx(-40.0)
    assert window_mean(erd, TIMES, (6.2, 6.9))[0] == pytest.approx(25.0)


def test_erd_percent_per_channel_reference():
    power = np.vstack([np.full(TIMES.size, 2.0), np.full(TIMES.size, 10.0)])
    power[:, TIMES >= 3.0] /= 2
    erd = erd_percent(power, TIMES, REFERENCE)
    np.testing.assert_allclose(window_mean(erd, TIMES, (3.5, 4.0)), [-50.0, -50.0])


def test_erd_percent_scale_invariant():
    power = 1 + np.random.default_rng(0).random((2, TIMES.size))
    np.testing.assert_allclose(erd_percent(power, TIMES, REFERENCE), erd_percent(1e-10 * power, TIMES, REFERENCE))


def test_erd_percent_zero_reference_raises():
    with pytest.raises(ValueError, match="reference"):
        erd_percent(np.zeros((1, TIMES.size)), TIMES, REFERENCE)


# --- window_mean -------------------------------------------------------------


def test_window_mean_over_last_axis():
    x = np.vstack([TIMES, 2 * TIMES])
    np.testing.assert_allclose(window_mean(x, TIMES, (1.0, 3.0)), [2.0, 4.0], atol=1e-9)


# --- compute_subject_erd (synthetic run) -------------------------------------

SFREQ = 250.0
TRIAL_S, N_TRIALS, FIRST_TRIAL_S = 8.0, 20, 1.0  # MNE can't detect an event at sample 0
EVENT_ID = {"left_hand": 1, "right_hand": 2}


def synthetic_run() -> mne.io.RawArray:
    """10 Hz rhythm at C3 and C4. During 3-6 s after each event its amplitude halves (power -75 %) at C3
    for right-hand trials and at C4 for left-hand trials: a contralateral ERD."""
    n = int((TRIAL_S * N_TRIALS + FIRST_TRIAL_S) * SFREQ)
    t = np.arange(n) / SFREQ
    amp = np.ones((2, n))
    stim = np.zeros(n)
    for i in range(N_TRIALS):
        start = int((FIRST_TRIAL_S + i * TRIAL_S) * SFREQ)
        code = 1 + i % 2
        stim[start] = code
        drop = (t >= start / SFREQ + 3) & (t < start / SFREQ + 6)
        amp[1 if code == 1 else 0, drop] = 0.5  # left hand -> C4 (row 1), right hand -> C3 (row 0)
    eeg = amp * np.sin(2 * np.pi * 10 * t) * 1e-5
    info = mne.create_info(["C3", "C4", "STI"], SFREQ, ch_types=["eeg", "eeg", "stim"])
    return mne.io.RawArray(np.vstack([eeg, stim]), info, verbose=False)


def test_compute_subject_erd_finds_contralateral_drop():
    res = compute_subject_erd([synthetic_run()], EVENT_ID, ["left_hand", "right_hand"], ["C3", "C4"],
                              (8.0, 12.0), 4, (0.0, 7.0), (1.0, 1.9), 0.25)
    summary = {name: window_mean(curve, res.times, (4.0, 5.5)) for name, curve in res.curves.items()}
    c3, c4 = res.channels.index("C3"), res.channels.index("C4")
    assert summary["right_hand"][c3] == pytest.approx(-75, abs=5)
    assert summary["left_hand"][c4] == pytest.approx(-75, abs=5)
    assert summary["right_hand"][c4] == pytest.approx(0, abs=5)
    assert summary["left_hand"][c3] == pytest.approx(0, abs=5)
    assert res.n_trials == {"left_hand": N_TRIALS // 2, "right_hand": N_TRIALS // 2}


# --- frequency_bands ---------------------------------------------------------


def test_frequency_bands_adjacent():
    assert frequency_bands(6, 12, 2) == [(6, 8), (8, 10), (10, 12)]


def test_frequency_bands_last_band_cut():
    assert frequency_bands(6, 11, 2) == [(6, 8), (8, 10), (10, 11)]


@pytest.mark.parametrize(("low", "high", "width"), [(6, 30, 0), (6, 30, -2), (30, 6, 2), (6, 6, 2)])
def test_frequency_bands_rejects_bad_input(low, high, width):
    with pytest.raises(ValueError):
        frequency_bands(low, high, width)


# --- strict windows, odd smoothing -------------------------------------------


@pytest.mark.parametrize(("start", "end"), [(6.5, 7.5), (-0.5, 0.5)])
def test_time_mask_rejects_partly_outside_window(start, end):
    with pytest.raises(ValueError, match="outside"):
        time_mask(TIMES, start, end)


def test_time_mask_accepts_axis_edges_with_float_noise():
    assert time_mask(TIMES, 0.0, TIMES[-1] + 1e-9).all()


@pytest.mark.parametrize(("seconds", "sfreq", "expected"), [(0.25, 250, 63), (0.252, 250, 63), (0.1, 250, 25), (0.0, 250, 1)])
def test_odd_length(seconds, sfreq, expected):
    assert odd_length(seconds, sfreq) == expected


def test_odd_length_rejects_negative():
    with pytest.raises(ValueError):
        odd_length(-0.1, 250)


def test_smooth_rejects_even_length():
    with pytest.raises(ValueError, match="odd"):
        smooth(np.ones(10), 62)


# --- induced power, evoked share ---------------------------------------------


def test_induced_power_removes_phase_locked_signal():
    phase_locked = np.tile(np.sin(np.linspace(0, 4 * np.pi, 50)), (10, 1, 1))  # same in every trial
    assert np.allclose(induced_power(phase_locked), 0.0)
    assert np.allclose(evoked_share(phase_locked)[0, 1:-1][np.abs(phase_locked[0, 0, 1:-1]) > 1e-6], 1.0)


def test_induced_power_keeps_random_phase_signal():
    rng = np.random.default_rng(0)
    phases = rng.uniform(0, 2 * np.pi, (400, 1, 1))
    x = np.sin(np.linspace(0, 8 * np.pi, 100)[None, None, :] + phases)  # random phase per trial
    share = evoked_share(x)
    assert share.mean() < 0.05
    assert induced_power(x).mean() == pytest.approx(trial_averaged_power(x).mean(), rel=0.05)


def test_evoked_share_zero_power_is_zero():
    assert np.all(evoked_share(np.zeros((3, 2, 5))) == 0.0)


# --- bootstrap ---------------------------------------------------------------


def test_bootstrap_window_erd_centers_on_true_value_and_is_reproducible():
    times = np.arange(0, 4, 0.01)
    rng = np.random.default_rng(1)
    amp = np.where(times >= 2, 0.5, 1.0)  # power drops to 25 % -> ERD -75 %
    phases = rng.uniform(0, 2 * np.pi, (60, 1, 1))
    epochs = amp * np.sin(2 * np.pi * 10 * times + phases) * (1 + 0.1 * rng.standard_normal((60, 1, times.size)))
    a = bootstrap_window_erd(epochs, times, (0.5, 1.5), (2.5, 3.5), 200, np.random.default_rng(7))
    b = bootstrap_window_erd(epochs, times, (0.5, 1.5), (2.5, 3.5), 200, np.random.default_rng(7))
    assert a.shape == (200, 1)
    np.testing.assert_array_equal(a, b)
    low, high = percentile_interval(a[:, 0], 95)
    assert low <= -75 <= high
    assert high - low < 10


def test_bootstrap_rejects_zero_resamples():
    with pytest.raises(ValueError):
        bootstrap_window_erd(np.ones((3, 1, 10)), np.arange(10.0), (0, 2), (3, 5), 0, np.random.default_rng(0))


def test_percentile_interval():
    samples = np.arange(101.0)
    assert percentile_interval(samples, 90) == pytest.approx((5.0, 95.0))


@pytest.mark.parametrize("level", [0, 100, -5])
def test_percentile_interval_rejects_bad_level(level):
    with pytest.raises(ValueError):
        percentile_interval(np.arange(10.0), level)
