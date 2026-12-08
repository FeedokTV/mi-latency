"""Decoders behind one interface: unfitted sklearn-style estimators, X shaped trials x channels x samples.
Decoders with `requires_run = True` (deep models) are fitted as `fit(X, y, run)`."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from mi_latency.decoders.csp_lda import make_csp_lda
from mi_latency.decoders.eegnet import make_eegnet
from mi_latency.decoders.shallow import make_shallow
from mi_latency.decoders.tangent_space import make_tangent_space

DECODERS: dict[str, Callable[..., Any]] = {
    "csp_lda": make_csp_lda,
    "tangent_space": make_tangent_space,
    "eegnet": make_eegnet,
    "shallow": make_shallow,
}


def make_decoder(name: str, params: Mapping[str, Any], seed: int) -> Any:
    if name not in DECODERS:
        raise ValueError(f"unknown decoder {name!r}; known: {sorted(DECODERS)}")
    return DECODERS[name](**params, seed=seed)


def make_decide(decoder: Any) -> Callable[[np.ndarray], Any]:
    """Timed decision path (latency benchmark and replay): one window, channels x samples, to one class label."""
    check_is_fitted(decoder)
    if hasattr(decoder, "decide"):
        return decoder.decide

    def decide(window: np.ndarray) -> Any:
        if window.ndim != 2:
            raise ValueError(f"need one window, channels x samples, got shape {window.shape}")
        return decoder.predict(window[None])[0]

    return decide
