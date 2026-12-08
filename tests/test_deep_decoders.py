"""Deep decoders: config wiring, last-run validation, best checkpoint, determinism, shapes, `fit_predict` path."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from braindecode.models import EEGNet, ShallowFBCSPNet
from sklearn.exceptions import NotFittedError

import mi_latency.decoders.deep as deep
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import Trials
from mi_latency.decoders import make_decoder
from mi_latency.decoders.deep import validation_mask
from mi_latency.evaluation import fit_predict

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
PARAMS = CONFIG["decoders"]
NAMES = sorted(PARAMS)
SFREQ = 250
N_CHANNELS, N_SAMPLES, N_RUNS = 22, 125, 6
VOLTS = 1e-5  # synthetic signals at about 10 µV, as recorded EEG in volts
FAST_EPOCHS = 2  # enough to exercise training; quality is tested separately


def synthetic(n_classes: int = 4, n_per_class: int = 24, seed: int = 0, gain: float = 1.5,
              n_samples: int = N_SAMPLES):
    """Trials whose class raises the variance of two channels, shuffled, with runs as equal blocks in time."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        scale = np.ones(N_CHANNELS)
        scale[2 * c:2 * c + 2] = gain
        X.append(rng.standard_normal((n_per_class, N_CHANNELS, n_samples)) * scale[:, None] * VOLTS)
        y += [f"class{c}"] * n_per_class
    order = rng.permutation(n_classes * n_per_class)
    X, y = np.concatenate(X)[order], np.array(y)[order]
    run = np.repeat(np.arange(N_RUNS), len(y) // N_RUNS)
    return X, y, run


def fast(name: str, **overrides):
    return make_decoder(name, PARAMS[name] | {"max_epochs": FAST_EPOCHS} | overrides, seed=0)


# --- validation_mask ---------------------------------------------------------------------------------------------

def test_validation_mask_selects_last_runs():
    run = np.array([0, 0, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(validation_mask(run, 1), run == 3)
    np.testing.assert_array_equal(validation_mask(run, 2), run >= 2)


def test_validation_mask_uses_run_index_not_position():
    run = np.array([5, 1, 5, 0, 1])  # trial order does not matter, the highest run index does
    np.testing.assert_array_equal(validation_mask(run, 1), run == 5)


@pytest.mark.parametrize(("run", "n_runs"), [([0, 1, 2], 0), ([0, 1, 2], 3), ([4, 4, 4], 1), ([], 1)])
def test_validation_mask_rejects_impossible_splits(run, n_runs):
    with pytest.raises(ValueError):
        validation_mask(np.array(run), n_runs)


# --- config wiring -----------------------------------------------------------------------------------------------

def test_config_settings_reach_the_model():
    X, y, run = synthetic()
    eegnet = fast("eegnet").fit(X, y, run)
    assert isinstance(eegnet.net_.module_, EEGNet)
    assert eegnet.net_.module_.drop_prob == PARAMS["eegnet"]["model_params"]["drop_prob"] == 0.5
    assert isinstance(eegnet.net_.optimizer_, torch.optim.Adam)
    assert eegnet.net_.batch_size == PARAMS["eegnet"]["batch_size"]
    assert "lr_scheduler" not in dict(eegnet.net_.callbacks_)

    shallow = fast("shallow").fit(X, y, run)
    assert isinstance(shallow.net_.module_, ShallowFBCSPNet)
    assert isinstance(shallow.net_.optimizer_, torch.optim.AdamW)
    group = shallow.net_.optimizer_.param_groups[0]
    assert group["weight_decay"] == PARAMS["shallow"]["optimizer_params"]["weight_decay"]
    assert group["initial_lr"] == PARAMS["shallow"]["optimizer_params"]["lr"]  # set by the cosine scheduler
    assert dict(shallow.net_.callbacks_)["early_stopping"].patience == PARAMS["shallow"]["patience"]


@pytest.mark.parametrize("name", NAMES)
def test_configured_lr_reaches_the_optimizer(name):
    """The optimizer gets the config's lr, not skorch's default of 0.01."""
    X, y, run = synthetic()
    group = fast(name).fit(X, y, run).net_.optimizer_.param_groups[0]
    start_lr = group.get("initial_lr", group["lr"])  # a scheduler moves lr and keeps the start in initial_lr
    assert start_lr == PARAMS[name]["optimizer_params"]["lr"]
    assert PARAMS["eegnet"]["optimizer_params"]["lr"] == 1e-3  # Adam's default, as in Lawhern et al. 2018


@pytest.mark.parametrize("name", NAMES)
def test_missing_lr_raises(name):
    X, y, run = synthetic()
    params = {k: v for k, v in PARAMS[name]["optimizer_params"].items() if k != "lr"}
    with pytest.raises(ValueError, match="lr explicitly"):
        fast(name, optimizer_params=params).fit(X, y, run)


@pytest.mark.parametrize(("setting", "value"), [("optimizer", "SGD"), ("lr_scheduler", "step")])
def test_unknown_optimizer_or_scheduler_raises(setting, value):
    X, y, run = synthetic()
    with pytest.raises(ValueError, match=f"unknown {setting}"):
        fast("shallow", **{setting: value}).fit(X, y, run)


def test_unknown_setting_raises():
    with pytest.raises(TypeError):
        make_decoder("eegnet", PARAMS["eegnet"] | {"not_a_setting": 1}, seed=0)


# --- fitting and prediction --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("length_s", CONFIG["windows"]["lengths_s"])
def test_every_window_length_fits_and_predicts(name, length_s):
    n_samples = round(length_s * SFREQ)
    X, y, run = synthetic(n_samples=n_samples)
    X_new, _, _ = synthetic(seed=1, n_samples=n_samples)
    predicted = fast(name, max_epochs=1).fit(X, y, run).predict(X_new)
    assert predicted.shape == (len(X_new),)
    assert set(predicted) <= set(y)


@pytest.mark.parametrize("name", NAMES)
def test_two_classes_and_label_types(name):
    X, y, run = synthetic(n_classes=2, n_per_class=48)  # 80 training trials: at least one full batch of 64
    labels = np.where(y == "class0", 7, 3)  # any label type comes back as given
    decoder = fast(name).fit(X, labels, run)
    assert decoder.training_summary()["n_steps"] > 0
    assert set(decoder.predict(X)) <= {3, 7}
    np.testing.assert_array_equal(decoder.classes_, [3, 7])


@pytest.mark.parametrize("name", NAMES)
def test_learns_separable_data(name):
    """With enough epochs both models separate a variance difference (the band-power cue of motor imagery)."""
    X, y, run = synthetic(n_per_class=60, gain=2.0)
    X_new, y_new, _ = synthetic(n_per_class=30, seed=1, gain=2.0)
    decoder = make_decoder(name, PARAMS[name] | {"max_epochs": 60}, seed=0).fit(X, y, run)
    assert np.mean(decoder.predict(X_new) == y_new) > 0.8


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_model_other_seed_other_model(name):
    X, y, run = synthetic()

    def weights(seed):
        decoder = make_decoder(name, PARAMS[name] | {"max_epochs": FAST_EPOCHS}, seed=seed).fit(X, y, run)
        return torch.cat([p.detach().flatten() for p in decoder.net_.module_.parameters()])

    assert torch.equal(weights(0), weights(0))
    assert not torch.equal(weights(0), weights(1))


def test_training_sees_only_the_training_runs(monkeypatch):
    """The network is fitted on the trials of runs 0-4 only; run 5 is the validation set and nothing else."""
    seen = {}

    class Recording(deep.EEGClassifier):
        def fit(self, X, y=None, **kwargs):
            seen["X"], seen["y"] = X, y
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(deep, "EEGClassifier", Recording)
    X, y, run = synthetic()
    decoder = fast("shallow").fit(X, y, run)
    train = run < run.max()
    np.testing.assert_array_equal(seen["X"], (X[train] * PARAMS["shallow"]["input_scale"]).astype(np.float32))
    np.testing.assert_array_equal(decoder.label_encoder_.inverse_transform(seen["y"]), y[train])
    valid_sizes = [sum(batch["valid_batch_size"] for batch in epoch["batches"] if "valid_batch_size" in batch)
                   for epoch in decoder.net_.history]
    assert valid_sizes == [np.sum(~train)] * decoder.n_epochs_


def test_without_patience_every_epoch_runs_and_the_best_weights_are_kept():
    X, y, run = synthetic()
    decoder = fast("eegnet", max_epochs=8).fit(X, y, run)
    valid_loss = decoder.net_.history[:, "valid_loss"]
    assert decoder.n_epochs_ == 8
    assert decoder.best_epoch_ == int(np.argmin(valid_loss)) + 1  # skorch counts epochs from 1

    valid = run == run.max()
    proba = decoder.net_.predict_proba(decoder._inputs(X[valid]))
    target = decoder.label_encoder_.transform(y[valid])
    loss = -np.mean(np.log(proba[np.arange(len(target)), target]))
    assert loss == pytest.approx(min(valid_loss), rel=1e-4)


def test_patience_stops_training_early():
    X, y, run = synthetic()
    decoder = fast("shallow", max_epochs=200, patience=1).fit(X, y, run)
    assert decoder.n_epochs_ < 200
    assert decoder.n_epochs_ == decoder.best_epoch_ + 1


@pytest.mark.parametrize("name", NAMES)
def test_predict_before_fit_raises(name):
    with pytest.raises(NotFittedError):
        fast(name).predict(synthetic()[0])


@pytest.mark.parametrize("name", NAMES)
def test_predict_does_not_change_the_model(name):
    X, y, run = synthetic()
    decoder = fast(name).fit(X, y, run)
    before = {k: v.clone() for k, v in decoder.net_.module_.state_dict().items()}
    decoder.predict(synthetic(seed=2)[0] * 5.0)
    after = decoder.net_.module_.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


@pytest.mark.parametrize(("X", "y", "run"), [
    (np.zeros((6, 22)), np.arange(6), np.arange(6)),               # not trials x channels x samples
    (np.zeros((6, 22, 125)), np.arange(5), np.arange(6)),          # lengths differ
])
def test_bad_inputs_raise(X, y, run):
    with pytest.raises(ValueError):
        fast("shallow").fit(X, y, run)


def test_input_scale_is_a_fixed_factor():
    decoder = fast("shallow")
    X = np.ones((2, 3, 4)) * VOLTS
    scaled = decoder._inputs(X)
    assert scaled.dtype == np.float32
    np.testing.assert_allclose(scaled, VOLTS * PARAMS["shallow"]["input_scale"], rtol=1e-6)


# --- evaluation path ---------------------------------------------------------------------------------------------

class _Spy:
    def __init__(self, requires_run: bool):
        self.requires_run = requires_run
        self.fit_kwargs = None

    def fit(self, X, y, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict(self, X):
        return np.zeros(len(X))


@pytest.mark.parametrize("requires_run", [True, False])
def test_fit_predict_passes_training_runs_only_when_required(requires_run):
    X, y, run = synthetic()
    train = Trials(X=X, y=y, artifact=np.zeros(len(y), bool), run=run)
    test = Trials(X=X[:5], y=y[:5], artifact=np.zeros(5, bool), run=np.full(5, 99))
    spy = _Spy(requires_run)
    fit_predict(spy, train, test)
    if requires_run:
        np.testing.assert_array_equal(spy.fit_kwargs["run"], run)
    else:
        assert spy.fit_kwargs == {}


def test_training_summary_after_fit_only():
    with pytest.raises(NotFittedError):
        fast("shallow").training_summary()
    X, y, run = synthetic()
    decoder = fast("eegnet").fit(X, y, run)
    summary = decoder.training_summary()
    assert summary["n_fit"] + summary["n_valid"] == len(y)
    assert summary["n_valid"] == np.sum(run == run.max())
    assert (summary["n_epochs"], summary["max_epochs"]) == (FAST_EPOCHS, FAST_EPOCHS)
    assert 1 <= summary["best_epoch"] <= FAST_EPOCHS
    assert summary["n_threads"] == PARAMS["eegnet"]["n_threads"]


# --- learning-curve options (off in the primary protocol) ---

def test_primary_defaults_keep_validation_drop_last_and_running_bn():
    decoder = make_decoder("eegnet", PARAMS["eegnet"], seed=0)
    assert (decoder.drop_last, decoder.recompute_bn) == (True, False)
    X, y, run = synthetic()
    fitted = fast("eegnet").fit(X, y, run)
    assert fitted.net_.iterator_train__drop_last is True
    assert "early_stopping" in dict(fitted.net_.callbacks_)


NO_VALIDATION = {"validation_runs": 0, "patience": None}


@pytest.mark.parametrize("name", NAMES)
def test_without_validation_all_trials_train_for_fixed_epochs(name, monkeypatch):
    seen = {}

    class Recording(deep.EEGClassifier):
        def fit(self, X, y=None, **kwargs):
            seen["n"] = len(X)
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(deep, "EEGClassifier", Recording)
    X, y, run = synthetic()
    decoder = fast(name, max_epochs=3, **NO_VALIDATION).fit(X, y, run)
    assert seen["n"] == len(y)
    summary = decoder.training_summary()
    assert (summary["n_fit"], summary["n_valid"]) == (len(y), 0)
    assert summary["n_epochs"] == summary["best_epoch"] == 3  # last weights kept
    assert "early_stopping" not in dict(decoder.net_.callbacks_)
    assert "valid_loss" not in decoder.net_.history[-1]


@pytest.mark.parametrize(("validation_runs", "patience"), [(0, 10), (-1, None)])
def test_invalid_validation_settings_raise(validation_runs, patience):
    X, y, run = synthetic()
    with pytest.raises(ValueError, match="validation_runs"):
        fast("shallow", validation_runs=validation_runs, patience=patience).fit(X, y, run)


@pytest.mark.parametrize(("drop_last", "steps_per_epoch"), [(True, 1), (False, 2)])
def test_drop_last_sets_the_steps_per_epoch(drop_last, steps_per_epoch):
    X, y, run = synthetic(n_per_class=12)  # 48 trials, batch 32 -> 1 full batch, or 2 with the partial one
    decoder = fast("shallow", max_epochs=2, batch_size=32, drop_last=drop_last, **NO_VALIDATION).fit(X, y, run)
    assert decoder.training_summary()["n_steps"] == 2 * steps_per_epoch


def batchnorm_inputs(module, X):
    """Input of every BatchNorm layer for X, with the network in eval mode (dropout off)."""
    norms = [m for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    captured = {}
    hooks = [norm.register_forward_hook(lambda m, inp, out, i=i: captured.__setitem__(i, inp[0].detach()))
             for i, norm in enumerate(norms)]
    module.eval()
    with torch.no_grad():
        module(torch.as_tensor(X))
    for hook in hooks:
        hook.remove()
    return norms, captured


def fitted_module(name):
    X, y, run = synthetic()
    decoder = fast(name, **NO_VALIDATION).fit(X, y, run)
    return decoder.net_.module_, decoder._inputs(X)


def batchnorm_stats(module):
    return [(m.running_mean.clone(), m.running_var.clone()) for m in module.modules()
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("batch_size", [7, 64])  # uneven, and several batches as in the fixed-epoch runs
def test_recompute_batchnorm_sets_the_statistics_of_the_inputs_seen_at_prediction(name, batch_size):
    """After recomputing, every BatchNorm layer's running mean / unbiased variance equal those of its input over all
    trials, with the network in eval mode (dropout off, earlier layers using their recomputed statistics)."""
    module, inputs = fitted_module(name)
    momenta = [m.momentum for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    deep.recompute_batchnorm(module, inputs, batch_size=batch_size)
    norms, captured = batchnorm_inputs(module, inputs)
    assert norms
    for i, norm in enumerate(norms):
        dims = [d for d in range(captured[i].ndim) if d != 1]
        torch.testing.assert_close(norm.running_mean, captured[i].mean(dim=dims), rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(norm.running_var, captured[i].var(dim=dims, unbiased=True), rtol=1e-4, atol=1e-6)
    assert [norm.momentum for norm in norms] == momenta
    assert not module.training


@pytest.mark.parametrize("name", NAMES)
def test_recompute_batchnorm_does_not_depend_on_the_batch_size(name):
    module, inputs = fitted_module(name)
    results = []
    for batch_size in (5, 64, len(inputs)):
        copy = deepcopy(module)
        deep.recompute_batchnorm(copy, inputs, batch_size=batch_size)
        results.append(batchnorm_stats(copy))
    for other in results[1:]:
        for (mean, var), (mean_o, var_o) in zip(results[0], other):
            torch.testing.assert_close(mean, mean_o, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(var, var_o, rtol=1e-5, atol=1e-7)


def test_recompute_batchnorm_needs_two_trials():
    module, inputs = fitted_module("eegnet")
    with pytest.raises(ValueError, match="at least 2"):
        deep.recompute_batchnorm(module, inputs[:1], batch_size=64)


@pytest.mark.parametrize("name", NAMES)
def test_recompute_bn_changes_only_the_batchnorm_statistics(name):
    X, y, run = synthetic()

    def state(recompute):
        decoder = fast(name, recompute_bn=recompute, **NO_VALIDATION).fit(X, y, run)
        return decoder.net_.module_.state_dict()

    plain, precise = state(False), state(True)
    stats = {k for k in plain if k.endswith(("running_mean", "running_var"))}
    assert stats
    assert all(torch.equal(plain[k], precise[k]) for k in plain if k not in stats and "num_batches" not in k)
    assert any(not torch.equal(plain[k], precise[k]) for k in stats)


@pytest.mark.parametrize("max_epochs", [1, 3])
def test_cosine_schedule_anneals_over_max_epochs_minus_one(max_epochs):
    """Braindecode's example schedule (T_max = max_epochs - 1): the first epoch runs at the configured lr and the
    last epoch at eta_min = 0 (matters only for fixed-epoch runs; early stopping ends before)."""
    X, y, run = synthetic()
    lr = PARAMS["shallow"]["optimizer_params"]["lr"]
    decoder = fast("shallow", max_epochs=max_epochs, patience=None, validation_runs=0, drop_last=False).fit(X, y, run)
    used = decoder.net_.history[:, "event_lr"]
    expected = [lr] if max_epochs == 1 else [lr, lr / 2, 0.0]
    np.testing.assert_allclose(used, expected, atol=1e-12)
