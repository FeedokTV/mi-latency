"""Timed-path check: timeit around the pipeline and each step, compared with the latency benchmark."""

import numpy as np
import pandas as pd
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.decoders import make_decoder
from mi_latency.scripts import check_timed_path as ctp

LATENCY = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")
CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6, 100))
    y = np.repeat([0, 1, 2, 3], 10)
    X[y == 1, 0] *= 3   # class structure, so the fits are well posed
    X[y == 2, 1] *= 3
    X[y == 3, 2] *= 3
    return X, y


@pytest.fixture(scope="module", params=["csp_lda", "tangent_space"])
def fitted(request, data):
    params = dict(CLASSICAL["decoders"][request.param]) | ({"n_components": 4} if request.param == "csp_lda" else {})
    return make_decoder(request.param, params, 0).fit(*data)


def test_config_section():
    settings = LATENCY["timed_path_check"]
    assert settings["check_decoders"] == ["csp_lda"]
    assert set(settings["check_decoders"]) <= set(settings["decoders"]) <= set(LATENCY["models"]["decoders"])
    assert settings["thread_setting"] == LATENCY["timing"]["primary_thread_setting"]
    assert settings["warmup_calls"] == LATENCY["timing"]["warmup_calls"] and settings["tolerance"] == 0.20
    assert settings["output"].startswith("results/latency_2a/") and "{seed}" in settings["output"]


def test_cycling_goes_round():
    seen = []
    call = ctp.cycling([1, 2, 3], seen.append)
    for _ in range(7):
        call()
    assert seen == [1, 2, 3, 1, 2, 3, 1]


def test_timeit_ms_discards_warmup_and_counts_calls():
    calls = []
    times = ctp.timeit_ms(lambda: calls.append(1), n_warmup=5, n_timed=20)
    assert len(calls) == 25 and times.shape == (20,) and (times >= 0).all()


@pytest.mark.parametrize("n_warmup, n_timed", [(-1, 10), (0, 0)])
def test_timeit_ms_rejects_bad_counts(n_warmup, n_timed):
    with pytest.raises(ValueError):
        ctp.timeit_ms(lambda: None, n_warmup, n_timed)


def test_step_calls_cover_the_pipeline(fitted, data):
    X, _ = data
    calls = ctp.step_calls(fitted, X[:3])
    assert [part for part, _ in calls] == [ctp.TOTAL, *(name for name, _ in fitted.steps)]
    total = dict(calls)[ctp.TOTAL]
    assert [total()[0] for _ in range(3)] == list(fitted.predict(X[:3]))
    last = dict(calls)[fitted.steps[-1][0]]
    assert [last()[0] for _ in range(3)] == list(fitted.predict(X[:3]))   # last step on the previous steps' output


def test_time_parts_other_is_total_minus_steps(fitted, data):
    rows = ctp.time_parts(fitted, data[0][:4], n_warmup=2, n_timed=10)
    parts = {row["part"]: row["p50_ms"] for row in rows}
    assert set(parts) == {ctp.TOTAL, ctp.OTHER, *(name for name, _ in fitted.steps)}
    steps = sum(v for k, v in parts.items() if k not in (ctp.TOTAL, ctp.OTHER))
    assert parts[ctp.OTHER] == pytest.approx(parts[ctp.TOTAL] - steps)
    assert all(row["n_timed"] == 10 for row in rows)


def check_rows(p50_total):
    return pd.DataFrame([{"subject": 1, "decoder": d, "window_s": 0.5, "part": part,
                          "p50_ms": p if part == ctp.TOTAL else 0.01}
                         for d, p in p50_total.items() for part in (ctp.TOTAL, "lda")])


def main_rows(p50=1.0, launches=(1, 2)):
    return pd.DataFrame([{"launch": launch, "subject": 1, "decoder": d, "window_s": 0.5, "thread_setting": t,
                          "path": path, "p50_ms": p50 * launch if t == "single" and path == "decide" else 99.0}
                         for launch in launches for d in ("csp_lda", "tangent_space")
                         for t in ("single", "multi") for path in ("decide", "wrapper")])


def test_compare_against_every_launch():
    # main p50: launch 1 = 1.0, launch 2 = 2.0; check 1.2 -> ratios 1.2 and 0.6
    out = ctp.compare(check_rows({"csp_lda": 1.2, "tangent_space": 1.2}), main_rows(), ["csp_lda"], "single",
                      "decide", 0.20)
    total = out[out.part == ctp.TOTAL].set_index("decoder")
    assert total.loc["csp_lda", "ratio_launch1"] == pytest.approx(1.2)
    assert total.loc["csp_lda", "ratio_launch2"] == pytest.approx(0.6)
    assert not total.loc["csp_lda", "within_tolerance"]
    assert pd.isna(total.loc["tangent_space", "within_tolerance"])          # not a check decoder
    assert out.loc[out.part != ctp.TOTAL, ["main_p50_ms_launch1", "ratio_launch1"]].isna().all().all()
    assert out.loc[out.part != ctp.TOTAL, "within_tolerance"].isna().all()


def test_compare_tolerance_boundary():
    for p50, expected in ((1.2, True), (0.8, True), (1.2001, False)):
        out = ctp.compare(check_rows({"csp_lda": p50}), main_rows(launches=(1,)), ["csp_lda"], "single", "decide",
                          0.20)
        assert bool(out.loc[out.part == ctp.TOTAL, "within_tolerance"].iloc[0]) is expected


def test_compare_needs_a_main_row():
    with pytest.raises(ValueError, match="no main-run row"):
        ctp.compare(check_rows({"csp_lda": 1.0}).assign(subject=2), main_rows(), ["csp_lda"], "single", "decide",
                    0.20)
