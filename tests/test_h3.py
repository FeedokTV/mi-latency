"""H3 rule: median W / p50 ratio per window, per-cell feasibility and dominance, and the outcome over launches."""

import pandas as pd
import pytest

from mi_latency import h3

DEEP, REF = ["eegnet", "shallow"], "tangent_space"
WINDOWS = [0.5, 1.0]


def rows(p50=None, p99=None, launches=(1, 2), subjects=(1, 2, 3), threads=("single",)):
    """Latency rows; p50 / p99 = {decoder: ms} (default: tangent space 1 ms, deep 10 ms; p99 = 2 x p50)."""
    p50 = {REF: 1.0, "eegnet": 10.0, "shallow": 10.0} | (p50 or {})
    out = []
    for launch in launches:
        for thread in threads:
            for subject in subjects:
                for decoder, value in p50.items():
                    for window in WINDOWS:
                        tail = (p99 or {}).get(decoder, 2 * value)
                        out.append({"launch": launch, "thread_setting": thread, "path": "decide",
                                    "subject": subject, "decoder": decoder, "window_s": window,
                                    "p50_ms": value, "p99_ms": tail})
    return pd.DataFrame(out)


def h3a(table, min_ratio=10):
    return h3.h3a_summary(h3.h3a_ratios(table, DEEP, REF, "p50_ms"), min_ratio)


def test_ratio_per_subject_and_window():
    ratios = h3.h3a_ratios(rows(p50={"eegnet": 5.0}), DEEP, REF, "p50_ms")
    assert len(ratios) == 2 * 3 * 2 * 2   # launches x subjects x windows x deep decoders
    assert set(ratios.loc[ratios.decoder == "eegnet", "ratio"]) == {5.0}
    assert set(ratios.loc[ratios.decoder == "shallow", "ratio"]) == {10.0}


def test_ratio_of_exactly_the_minimum_holds():
    assert h3a(rows()).holds.all()
    assert not h3a(rows(p50={"eegnet": 9.999})).query("decoder == 'eegnet'").holds.any()


def test_median_over_subjects_not_mean():
    table = rows()
    table.loc[(table.subject == 1) & (table.decoder == "eegnet"), "p50_ms"] = 100.0   # outliers on both sides of 10
    table.loc[(table.subject == 2) & (table.decoder == "eegnet"), "p50_ms"] = 1.0
    summary = h3a(table).query("decoder == 'eegnet'")
    assert set(summary.median_ratio) == {10.0}          # mean would be 37
    assert set(summary.min_ratio) == {1.0} and set(summary.max_ratio) == {100.0}
    assert set(summary.n_subjects) == {3}


def test_single_subject():
    summary = h3a(rows(subjects=(4,)))
    assert set(summary.n_subjects) == {1} and summary.holds.all()


def test_missing_reference_cell_raises():
    table = rows()
    table = table.drop(table.index[(table.decoder == REF) & (table.subject == 2) & (table.window_s == 1.0)
                                   & (table.launch == 1)])
    with pytest.raises(ValueError, match="incomplete"):
        h3.h3a_ratios(table, DEEP, REF, "p50_ms")


def test_missing_deep_decoder_raises():
    table = rows()
    with pytest.raises(ValueError, match="missing"):
        h3.h3a_ratios(table[table.decoder != "shallow"], DEEP, REF, "p50_ms")


def test_non_positive_latency_raises():
    with pytest.raises(ValueError, match="positive"):
        h3.h3a_ratios(rows(p50={REF: 0.0}), DEEP, REF, "p50_ms")
    with pytest.raises(ValueError, match="positive"):
        h3.h3b_summary(rows(p99={REF: -1.0}), "p99_ms", 100, 10)


def test_h3b_feasibility_is_strictly_below_the_step():
    summary = h3.h3b_summary(rows(p99={"eegnet": 100.0}), "p99_ms", 100, 1)
    assert not summary.query("decoder == 'eegnet'").feasible.any()
    assert summary.query("decoder != 'eegnet'").feasible.all()


def test_h3b_dominance_at_exactly_the_factor_holds():
    # W = 0.5 s = 500 ms; p99 = 50 ms -> W / p99 = 10
    summary = h3.h3b_summary(rows(p99={"eegnet": 50.0}), "p99_ms", 100, 10)
    eegnet = summary.query("decoder == 'eegnet'").set_index(["launch", "window_s"])
    assert eegnet.dominant.all()
    assert eegnet.min_window_over_tail.xs(0.5, level="window_s").eq(10).all()
    assert not h3.h3b_summary(rows(p99={"eegnet": 50.1}), "p99_ms", 100, 10).query(
        "decoder == 'eegnet' and window_s == 0.5").dominant.any()


def test_h3b_needs_every_subject():
    table = rows()
    table.loc[(table.subject == 3) & (table.decoder == REF) & (table.window_s == 1.0), "p99_ms"] = 150.0
    summary = h3.h3b_summary(table, "p99_ms", 100, 10).query("decoder == @REF and window_s == 1.0")
    assert not summary.feasible.any() and not summary.dominant.any()
    assert set(summary.max_tail_ms) == {150.0}


@pytest.mark.parametrize("holds, expected", [([True, True], h3.SUPPORTED), ([False, False], h3.NOT_SUPPORTED),
                                             ([True, False], h3.INCONSISTENT), ([True], h3.SUPPORTED)])
def test_overall_outcome(holds, expected):
    assert h3.overall(holds) == expected


def test_overall_needs_a_launch():
    with pytest.raises(ValueError):
        h3.overall([])


def test_verdict_per_launch_and_overall():
    table = rows(threads=("single", "multi"))
    # launch 2, single thread: one EEGNet window below the ratio -> H3a holds in launch 1 only
    table.loc[(table.launch == 2) & (table.thread_setting == "single") & (table.decoder == "eegnet")
              & (table.window_s == 0.5), "p50_ms"] = 5.0
    result = h3.verdict(h3a(table), h3.h3b_summary(table, "p99_ms", 100, 10)).set_index(["thread_setting", "part"])
    assert result.loc[("single", "H3a"), "outcome"] == h3.INCONSISTENT
    assert bool(result.loc[("single", "H3a"), "holds_launch1"])
    assert not bool(result.loc[("single", "H3a"), "holds_launch2"])
    assert result.loc[("multi", "H3a"), "outcome"] == h3.SUPPORTED
    assert set(result.xs("H3b", level="part").outcome) == {h3.SUPPORTED}
    assert set(result.index.get_level_values("part")) == {"H3a", "H3b (i) feasibility", "H3b (ii) dominance", "H3b"}


def test_verdict_h3b_needs_both_parts():
    table = rows(p99={"shallow": 60.0})   # feasible (< 100 ms) but W = 0.5 s < 10 x 60 ms
    result = h3.verdict(h3a(table), h3.h3b_summary(table, "p99_ms", 100, 10)).set_index("part")
    assert result.loc["H3b (i) feasibility", "outcome"] == h3.SUPPORTED
    assert result.loc["H3b (ii) dominance", "outcome"] == h3.NOT_SUPPORTED
    assert result.loc["H3b", "outcome"] == h3.NOT_SUPPORTED


def test_check_complete():
    table = rows()
    h3.check_complete(table, h3.CELL)
    with pytest.raises(ValueError, match="duplicated"):
        h3.check_complete(pd.concat([table, table.iloc[:1]]), h3.CELL)
    with pytest.raises(ValueError, match="same cells"):
        h3.check_complete(table.drop(table.index[0]), h3.CELL)


def test_window_summary_over_subjects_and_launches():
    table = rows()
    table.loc[(table.launch == 2) & (table.subject == 1) & (table.decoder == REF), "p99_ms"] = 7.0
    summary = h3.window_summary(table, "p50_ms", "p99_ms").set_index(["decoder", "window_s"])
    assert set(summary.n_rows) == {6}                      # 3 subjects x 2 launches
    assert summary.loc[(REF, 0.5), "median_p50_ms"] == 1.0
    assert summary.loc[(REF, 0.5), "max_p99_ms"] == 7.0
    assert summary.loc[("eegnet", 1.0), "max_p99_ms"] == 20.0
