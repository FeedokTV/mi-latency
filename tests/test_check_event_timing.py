import numpy as np
import pytest

from mi_latency.scripts.check_event_timing import global_field_power, window_peaks

TIMES = np.linspace(-1.0, 3.0, 401)  # 10 ms steps
BASELINE = [-1.0, -0.2]


def gfp_with_bursts(bursts: dict[float, float]) -> np.ndarray:
    """Flat GFP of 1 with a one-sample burst of the given height at each time."""
    gfp = np.ones_like(TIMES)
    for time, height in bursts.items():
        gfp[np.argmin(np.abs(TIMES - time))] = height
    return gfp


def test_global_field_power_is_std_across_channels():
    evoked = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(global_field_power(evoked), [1.0, 0.0])


def test_global_field_power_single_channel_is_zero():
    assert np.allclose(global_field_power(np.ones((1, 5))), 0.0)


def test_window_peaks_finds_time_and_ratio():
    gfp = gfp_with_bursts({0.2: 10.0, 2.3: 20.0})
    peaks = window_peaks(gfp, TIMES, {"tone": [0.0, 0.5], "cue": [2.0, 2.5], "quiet": [1.25, 1.75]}, BASELINE)
    assert peaks["tone"] == pytest.approx((0.2, 10.0))
    assert peaks["cue"] == pytest.approx((2.3, 20.0))
    assert peaks["quiet"][1] == pytest.approx(1.0)


def test_window_peaks_includes_window_edges():
    peaks = window_peaks(gfp_with_bursts({0.5: 5.0}), TIMES, {"w": [0.0, 0.5]}, BASELINE)
    assert peaks["w"] == pytest.approx((0.5, 5.0))


def test_window_peaks_window_outside_epoch():
    with pytest.raises(ValueError, match="outside"):
        window_peaks(np.ones_like(TIMES), TIMES, {"late": [4.0, 5.0]}, BASELINE)


def test_window_peaks_zero_baseline():
    with pytest.raises(ValueError, match="baseline"):
        window_peaks(np.zeros_like(TIMES), TIMES, {"w": [0.0, 0.5]}, BASELINE)


def test_window_peaks_no_windows():
    assert window_peaks(np.ones_like(TIMES), TIMES, {}, BASELINE) == {}
