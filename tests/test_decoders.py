"""Tests for the classical decoders: one interface, shapes, determinism, state only from fit."""

import numpy as np
import pytest
from joblib import hash as joblib_hash
from sklearn.exceptions import NotFittedError

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.decoders import DECODERS, make_decoder

PARAMS = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")["decoders"]
NAMES = sorted(PARAMS)
N_CHANNELS, N_SAMPLES = 22, 125  # 0.5 s at 250 Hz, the shortest window


# Amplitude gain of the class-specific channels: power ratio 2.25, the order of real ERD/ERS changes. MNE's
# multiclass CSP ranks components by an approximate mutual information that fails at extreme ratios (~9).
CLASS_GAIN = 1.5


def synthetic(n_classes: int, n_per_class: int = 30, seed: int = 0, gain: float = CLASS_GAIN):
    """Trials whose class raises the variance of two channels, so a spatial-power decoder can separate them."""
    rng = np.random.default_rng(seed)
    labels = [f"class{c}" for c in range(n_classes)]
    X, y = [], []
    for c, label in enumerate(labels):
        scale = np.ones(N_CHANNELS)
        scale[2 * c:2 * c + 2] = gain
        X.append(rng.standard_normal((n_per_class, N_CHANNELS, N_SAMPLES)) * scale[:, None])
        y += [label] * n_per_class
    return np.concatenate(X), np.array(y)


def test_configs_list_every_decoder():
    deep_params = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")["decoders"]
    assert set(PARAMS) | set(deep_params) == set(DECODERS)
    assert not set(PARAMS) & set(deep_params)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n_classes", [2, 4])
def test_fit_predict_shapes_and_separable_data(name, n_classes):
    X, y = synthetic(n_classes)
    X_new, y_new = synthetic(n_classes, seed=1)
    decoder = make_decoder(name, PARAMS[name], seed=0).fit(X, y)
    predicted = decoder.predict(X_new)
    assert predicted.shape == y_new.shape
    assert set(predicted) <= set(y)
    assert np.mean(predicted == y_new) > 0.9


@pytest.mark.parametrize("name", NAMES)
def test_fit_is_deterministic(name):
    X, y = synthetic(4)
    X_new, _ = synthetic(4, seed=1)
    first = make_decoder(name, PARAMS[name], seed=0).fit(X, y).predict(X_new)
    second = make_decoder(name, PARAMS[name], seed=0).fit(X, y).predict(X_new)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("name", NAMES)
def test_predict_before_fit_raises(name):
    with pytest.raises((NotFittedError, AttributeError, ValueError)):
        make_decoder(name, PARAMS[name], seed=0).predict(synthetic(2)[0])


@pytest.mark.parametrize("name", NAMES)
def test_predict_does_not_change_fitted_state(name):
    X, y = synthetic(4)
    decoder = make_decoder(name, PARAMS[name], seed=0).fit(X, y)
    before = joblib_hash(decoder)
    decoder.predict(synthetic(4, seed=2)[0] * 5.0)
    assert joblib_hash(decoder) == before


@pytest.mark.parametrize("name", NAMES)
def test_factory_returns_fresh_unfitted_decoders(name):
    X, y = synthetic(2)
    fitted = make_decoder(name, PARAMS[name], seed=0).fit(X, y)
    fresh = make_decoder(name, PARAMS[name], seed=0)
    assert fresh is not fitted
    with pytest.raises((NotFittedError, AttributeError, ValueError)):
        fresh.predict(X)


def test_settings_come_from_config():
    csp = make_decoder("csp_lda", PARAMS["csp_lda"], seed=0).named_steps
    assert csp["csp"].n_components == PARAMS["csp_lda"]["n_components"]
    assert csp["lda"].shrinkage == PARAMS["csp_lda"]["lda_shrinkage"]
    ts = make_decoder("tangent_space", PARAMS["tangent_space"], seed=3).named_steps
    assert ts["cov"].estimator == PARAMS["tangent_space"]["cov_estimator"]
    assert ts["lr"].C == PARAMS["tangent_space"]["lr_C"]
    assert ts["lr"].random_state == 3


def test_unknown_decoder_and_unknown_setting():
    with pytest.raises(ValueError, match="unknown decoder"):
        make_decoder("svm", {}, seed=0)
    with pytest.raises(TypeError):
        make_decoder("csp_lda", PARAMS["csp_lda"] | {"not_a_setting": 1}, seed=0)


@pytest.mark.parametrize(("gain", "ranked_first"), [(CLASS_GAIN, True), (3.0, False)])
def test_multiclass_csp_ranking_limit(gain, ranked_first):
    """Pins MNE 1.13.2 behaviour: with 4 classes the informative components rank first at a power ratio of 2.25
    but last at 9. If this fails, MNE's ranking changed."""
    X, y = synthetic(4, n_per_class=60, gain=gain)
    csp = make_decoder("csp_lda", PARAMS["csp_lda"], seed=0).fit(X, y).named_steps["csp"]
    top = np.abs(csp.filters_[:PARAMS["csp_lda"]["n_components"]]).argmax(axis=1)
    assert np.all(top < 2 * 4) == ranked_first
