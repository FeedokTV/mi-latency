"""Deep decoders: a Braindecode architecture trained trialwise with `EEGClassifier` (skorch), validated on the
last run(s) of the training session, best checkpoint kept. Input is the band-passed window times a fixed
`input_scale`. `recompute_bn` follows "precise BN" (Wu & Johnson 2021, preprint).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.util import set_random_seeds
from skorch.callbacks import EarlyStopping, LRScheduler
from skorch.dataset import Dataset
from skorch.helper import predefined_split
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
LR_SCHEDULERS = {"cosine": "CosineAnnealingLR"}  # config name -> torch scheduler, stepped once per epoch


def validation_mask(run: np.ndarray, n_runs: int) -> np.ndarray:
    """True for the trials of the last `n_runs` runs (highest run indices)."""
    run = np.asarray(run)
    runs = np.unique(run)
    if n_runs < 1:
        raise ValueError(f"need at least one validation run, got {n_runs}")
    if len(runs) <= n_runs:
        raise ValueError(f"{len(runs)} run(s) leave no training run after holding out {n_runs} for validation")
    return np.isin(run, runs[-n_runs:])


@torch.no_grad()
def recompute_batchnorm(module: torch.nn.Module, X: np.ndarray, batch_size: int) -> None:
    """Set every BatchNorm layer's running statistics to the exact mean and unbiased variance of its input over `X`.
    Layers are done in network order in eval mode, so each sees the statistics already set before it."""
    if len(X) < 2:
        raise ValueError(f"need at least 2 trials for a variance, got {len(X)}")
    norms = [m for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    module.eval()
    for norm in norms:
        sums = {"n": 0, "x": 0.0, "xx": 0.0}  # per-channel float64 sums

        def accumulate(_, inputs, __, sums=sums):
            x = inputs[0].double().transpose(0, 1).flatten(1)  # channels x values
            sums["n"] += x.shape[1]
            sums["x"] = sums["x"] + x.sum(dim=1)
            sums["xx"] = sums["xx"] + (x * x).sum(dim=1)

        hook = norm.register_forward_hook(accumulate)
        try:
            for start in range(0, len(X), batch_size):
                module(torch.as_tensor(X[start:start + batch_size]))
        finally:
            hook.remove()
        mean = sums["x"] / sums["n"]
        var = (sums["xx"] - sums["n"] * mean * mean) / (sums["n"] - 1)
        norm.running_mean.copy_(mean)
        norm.running_var.copy_(var)


class DeepDecoder(ClassifierMixin, BaseEstimator):
    """`fit(X, y, run)` / `predict(X)`, X shaped trials x channels x samples.

    The last `validation_runs` runs validate checkpointing; `patience=None` keeps the best weights over all
    `max_epochs`. With `validation_runs=0` the last weights are kept (`patience` must be None).
    """

    requires_run = True

    def __init__(self, architecture: type[torch.nn.Module], model_params: Mapping[str, Any], optimizer: str,
                 optimizer_params: Mapping[str, Any], lr_scheduler: str | None, batch_size: int, max_epochs: int,
                 patience: int | None, validation_runs: int, input_scale: float, n_threads: int, seed: int,
                 drop_last: bool = True, recompute_bn: bool = False):
        self.architecture = architecture
        self.model_params = model_params
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.lr_scheduler = lr_scheduler
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_runs = validation_runs
        self.input_scale = input_scale
        self.n_threads = n_threads
        self.seed = seed
        self.drop_last = drop_last
        self.recompute_bn = recompute_bn

    def _inputs(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"need trials x channels x samples, got shape {X.shape}")
        return (X * self.input_scale).astype(np.float32)

    def _callbacks(self) -> list[tuple[str, Any]]:
        callbacks = []
        if self.validation_runs > 0:
            # Patience above max_epochs never triggers: the run only keeps the best weights.
            patience = self.max_epochs + 1 if self.patience is None else self.patience
            callbacks.append(("early_stopping", EarlyStopping(monitor="valid_loss", patience=patience,
                                                              load_best=True)))
        if self.lr_scheduler is not None:
            if self.lr_scheduler not in LR_SCHEDULERS:
                raise ValueError(f"unknown lr_scheduler {self.lr_scheduler!r}; known: {sorted(LR_SCHEDULERS)}")
            # Braindecode's example anneals over max_epochs - 1 steps; at least 1 so a one-epoch run works.
            callbacks.append(("lr_scheduler", LRScheduler(LR_SCHEDULERS[self.lr_scheduler],
                                                          T_max=max(self.max_epochs - 1, 1))))
        return callbacks

    def _make_module(self) -> torch.nn.Module:
        return self.architecture(n_chans=self.n_chans_, n_outputs=len(self.label_encoder_.classes_),
                                 n_times=self.n_times_, **self.model_params)

    def _make_net(self, module: torch.nn.Module, train_split: Any) -> EEGClassifier:
        return EEGClassifier(
            module,
            optimizer=OPTIMIZERS[self.optimizer],
            train_split=train_split,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            callbacks=self._callbacks(),
            classes=np.arange(len(self.label_encoder_.classes_)),
            device="cpu",
            verbose=0,
            iterator_train__drop_last=self.drop_last,
            **{f"optimizer__{key}": value for key, value in self.optimizer_params.items()},
        )

    def __getstate__(self) -> dict[str, Any]:
        """Store the network as its `state_dict`: parametrized layers (EEGNet's max-norm) do not pickle directly."""
        state = dict(super().__getstate__())  # a copy: the base may return the instance's own __dict__
        if "net_" in state:
            state["module_state_"] = state.pop("net_").module_.state_dict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild the network from the settings and load its weights, in eval mode (training history is dropped)."""
        state = dict(state)
        weights = state.pop("module_state_", None)
        super().__setstate__(state)
        if weights is not None:
            self.net_ = self._make_net(self._make_module(), train_split=None).initialize()
            self.net_.module_.load_state_dict(weights)
            self.net_.module_.eval()

    def fit(self, X: np.ndarray, y: np.ndarray, run: np.ndarray) -> "DeepDecoder":
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer {self.optimizer!r}; known: {sorted(OPTIMIZERS)}")
        if "lr" not in self.optimizer_params:
            # skorch would otherwise pass its own lr=0.01, not the optimizer's default.
            raise ValueError("optimizer_params must set lr explicitly")
        if self.validation_runs < 0 or (self.validation_runs == 0 and self.patience is not None):
            raise ValueError(f"validation_runs={self.validation_runs} with patience={self.patience}: without "
                             "validation there is no early stopping (patience must be None)")
        X, y, run = self._inputs(X), np.asarray(y), np.asarray(run)
        if not len(X) == len(y) == len(run):
            raise ValueError(f"X, y and run differ in length: {len(X)}, {len(y)}, {len(run)}")
        valid = (validation_mask(run, self.validation_runs) if self.validation_runs > 0
                 else np.zeros(len(y), dtype=bool))
        self.label_encoder_ = LabelEncoder().fit(y)
        target = self.label_encoder_.transform(y).astype(np.int64)

        torch.set_num_threads(self.n_threads)
        torch.use_deterministic_algorithms(True)
        set_random_seeds(self.seed, cuda=False)
        np.random.seed(self.seed)
        self.n_chans_, self.n_times_ = X.shape[1:]
        train_split = predefined_split(Dataset(X[valid], target[valid])) if valid.any() else None
        self.net_ = self._make_net(self._make_module(), train_split)
        self.net_.fit(X[~valid], target[~valid])
        if self.recompute_bn:
            recompute_batchnorm(self.net_.module_, X[~valid], self.batch_size)
        self.net_.module_.eval()  # `decide` calls the module directly, bypassing skorch
        self.classes_ = self.label_encoder_.classes_
        self.n_epochs_ = len(self.net_.history)
        self.best_epoch_ = (int(dict(self.net_.callbacks_)["early_stopping"].best_epoch_) if valid.any()
                            else self.n_epochs_)  # without validation the last weights are kept
        self.n_fit_, self.n_valid_ = int((~valid).sum()), int(valid.sum())
        self.n_steps_ = sum(1 for epoch in self.net_.history for batch in epoch["batches"] if "train_loss" in batch)
        return self

    def training_summary(self) -> dict[str, int | bool]:
        """Training columns for the results row."""
        check_is_fitted(self, "net_")
        return {"n_fit": self.n_fit_, "n_valid": self.n_valid_, "n_epochs": self.n_epochs_,
                "best_epoch": self.best_epoch_, "max_epochs": self.max_epochs, "n_steps": self.n_steps_,
                "n_threads": self.n_threads, "drop_last": self.drop_last, "recompute_bn": self.recompute_bn}

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "net_")
        return self.label_encoder_.inverse_transform(self.net_.predict(self._inputs(X)))

    def decide(self, window: np.ndarray) -> Any:
        """One window, channels x samples, to one class label via the module's forward pass, without skorch.
        No fitted check, to keep the timed path minimal."""
        if window.ndim != 2:
            raise ValueError(f"need one window, channels x samples, got shape {window.shape}")
        with torch.inference_mode():
            scores = self.net_.module_(torch.from_numpy(self._inputs(window[None])))
        return self.classes_[int(scores.argmax(dim=1)[0])]
