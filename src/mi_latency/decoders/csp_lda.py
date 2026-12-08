"""CSP + LDA: MNE's multiclass CSP, log band power, shrinkage LDA."""

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


def make_csp_lda(n_components: int, reg: float | str | None, lda_solver: str, lda_shrinkage: float | str | None,
                 seed: int) -> Pipeline:
    """`seed` is unused (deterministic); input must be band-passed already."""
    return Pipeline([
        ("csp", CSP(n_components=n_components, reg=reg, log=True, transform_into="average_power")),
        ("lda", LinearDiscriminantAnalysis(solver=lda_solver, shrinkage=lda_shrinkage)),
    ])
