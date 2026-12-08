"""Riemannian tangent space + logistic regression."""

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def make_tangent_space(cov_estimator: str, metric: str, lr_C: float, lr_max_iter: int, seed: int) -> Pipeline:
    return Pipeline([
        ("cov", Covariances(estimator=cov_estimator)),
        ("ts", TangentSpace(metric=metric)),
        ("lr", LogisticRegression(C=lr_C, max_iter=lr_max_iter, random_state=seed)),
    ])
