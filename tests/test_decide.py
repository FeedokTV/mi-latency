"""The batch-1 `decide` path: same labels as batch `predict`, one window per call, no fitting or dropout."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.decoders import make_decide, make_decoder

CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DEEP = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
PARAMS = CLASSICAL["decoders"] | DEEP["decoders"]
NAMES = sorted(PARAMS)
DEEP_NAMES = sorted(DEEP["decoders"])
WINDOWS_S = CLASSICAL["windows"]["lengths_s"]
SFREQ = 250
N_CHANNELS, N_RUNS = 22, 6
VOLTS = 1e-5  # about 10 µV, as recorded EEG in volts
DEEP_EPOCHS = 5  # enough for labels that are not all one class; quality is tested elsewhere


def synthetic(n_samples: int, seed: int, n_classes: int = 4, n_per_class: int = 24, gain: float = 1.5):
    """Trials whose class raises the variance of two channels, shuffled, runs as equal blocks."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        scale = np.ones(N_CHANNELS)
        scale[2 * c:2 * c + 2] = gain
        X.append(rng.standard_normal((n_per_class, N_CHANNELS, n_samples)) * scale[:, None] * VOLTS)
        y += [f"class{c}"] * n_per_class
    order = rng.permutation(n_classes * n_per_class)
    X, y = np.concatenate(X)[order], np.array(y)[order]
    return X, y, np.repeat(np.arange(N_RUNS), len(y) // N_RUNS)


def fitted(name: str, n_samples: int, **overrides):
    params = PARAMS[name] | ({"max_epochs": DEEP_EPOCHS} if name in DEEP_NAMES else {}) | overrides
    decoder = make_decoder(name, params, seed=0)
    X, y, run = synthetic(n_samples, seed=0)
    return decoder.fit(X, y, run) if getattr(decoder, "requires_run", False) else decoder.fit(X, y)


@pytest.mark.parametrize("window_s", WINDOWS_S)
@pytest.mark.parametrize("name", NAMES)
def test_batch_one_decide_equals_batch_predict(name, window_s):
    n_samples = round(window_s * SFREQ)
    decoder = fitted(name, n_samples)
    X_new, _, _ = synthetic(n_samples, seed=1)
    batch = decoder.predict(X_new)
    decide = make_decide(decoder)
    single = np.array([decide(window) for window in X_new])
    assert len(set(batch)) > 1  # otherwise the comparison would be trivial
    np.testing.assert_array_equal(single, batch)
    assert single.dtype == batch.dtype


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("shape", [(1, N_CHANNELS, 125), (N_CHANNELS * 125,), (2, N_CHANNELS, 125)])
def test_decide_takes_exactly_one_window(name, shape):
    decide = make_decide(fitted(name, 125))
    with pytest.raises(ValueError, match="one window"):
        decide(np.zeros(shape))


@pytest.mark.parametrize("name", NAMES)
def test_decide_needs_a_fitted_decoder(name):
    with pytest.raises(NotFittedError):
        make_decide(make_decoder(name, PARAMS[name], seed=0))


@pytest.mark.parametrize("name", NAMES)
def test_decide_leaves_window_and_model_unchanged(name):
    decoder = fitted(name, 125)
    X_new, _, _ = synthetic(125, seed=1)
    before = decoder.predict(X_new)
    window = X_new[0].copy()
    decide = make_decide(decoder)
    labels = {decide(window) for _ in range(20)}  # dropout would make repeated calls differ
    assert len(labels) == 1
    np.testing.assert_array_equal(window, X_new[0])
    np.testing.assert_array_equal(decoder.predict(X_new), before)


@pytest.mark.parametrize("name", DEEP_NAMES)
@pytest.mark.parametrize("overrides", [{}, {"recompute_bn": True},
                                       {"validation_runs": 0, "patience": None, "drop_last": False}])
def test_deep_module_in_eval_mode_after_fit(name, overrides):
    decoder = fitted(name, 125, **overrides)
    assert not any(m.training for m in decoder.net_.module_.modules())


@pytest.mark.parametrize("name", DEEP_NAMES)
def test_deep_decide_uses_the_module_not_skorch(name, monkeypatch):
    decoder = fitted(name, 125)
    X_new, _, _ = synthetic(125, seed=1)
    expected = decoder.predict(X_new[:5])

    def no_skorch(*args, **kwargs):
        raise AssertionError("decide went through skorch")

    monkeypatch.setattr(decoder.net_, "predict", no_skorch)
    monkeypatch.setattr(decoder.net_, "predict_proba", no_skorch)
    monkeypatch.setattr(decoder.net_, "forward", no_skorch)
    decide = make_decide(decoder)
    np.testing.assert_array_equal([decide(w) for w in X_new[:5]], expected)
