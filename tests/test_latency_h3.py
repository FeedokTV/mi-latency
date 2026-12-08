"""Tests for the H3 script of the latency benchmark."""

import pandas as pd
import pytest

from mi_latency import h3
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import latency_h3

LATENCY_CONFIG = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")


def rows(launches=(1, 2)):
    p50 = {"tangent_space": 1.0, "csp_lda": 0.5, "eegnet": 2.0, "shallow": 3.0}
    out = []
    for launch in launches:
        for subject in (1, 2):
            for thread in ("single", "multi"):
                for decoder, value in p50.items():
                    for path in ("decide", "wrapper") if decoder in ("eegnet", "shallow") else ("decide",):
                        for window in (0.5, 1.0):
                            v = value * (1 + 0.1 * (launch - 1))
                            out.append({"launch": launch, "subject": subject, "decoder": decoder,
                                        "window_s": window, "thread_setting": thread, "path": path,
                                        "p50_ms": v, "p99_ms": 2 * v})
    return pd.DataFrame(out)


def test_h3_section_as_d20():
    settings = LATENCY_CONFIG["h3"]
    assert settings["reference_decoder"] == "tangent_space"
    assert settings["deep_decoders"] == ["eegnet", "shallow"]
    assert (settings["ratio_statistic"], settings["min_ratio"]) == ("p50_ms", 10)
    assert (settings["tail_statistic"], settings["step_ms"], settings["dominance_factor"]) == ("p99_ms", 100, 10)
    assert set(settings["deep_decoders"]) | {settings["reference_decoder"]} <= set(LATENCY_CONFIG["models"]["decoders"])


def test_h3_outputs_are_seeded_files():
    for path in LATENCY_CONFIG["h3"]["outputs"].values():
        assert path.startswith("results/latency_2a/") and "{seed}" in path
    assert len(set(LATENCY_CONFIG["h3"]["outputs"].values())) == len(LATENCY_CONFIG["h3"]["outputs"])


def test_launch_spread_per_cell_and_path():
    spread = latency_h3.launch_spread(rows(), ["p50_ms", "p99_ms"])
    assert len(spread) == len(rows(launches=(1,)))
    assert spread["p50_ms_spread"].round(12).eq(0.1).all() and spread["p99_ms_spread"].round(12).eq(0.1).all()
    assert {"p50_ms_launch1", "p50_ms_launch2", "p99_ms_launch2"} <= set(spread.columns)
    assert set(spread.path) == {"decide", "wrapper"}


def test_evaluate_uses_the_primary_path_only():
    table = rows()
    table.loc[table.path == "wrapper", "p99_ms"] = 1000.0   # would fail H3b if the wrapper path were used
    tables = latency_h3.evaluate(table, LATENCY_CONFIG["h3"], "decide", "single")
    assert set(tables) == set(LATENCY_CONFIG["h3"]["outputs"])
    verdict = tables["verdict"].set_index(["thread_setting", "part"])
    assert set(verdict.xs("H3b", level="part").outcome) == {h3.SUPPORTED}
    assert set(verdict.xs("H3a", level="part").outcome) == {h3.NOT_SUPPORTED}   # ratios 2 and 3
    assert dict(zip(tables["verdict"].thread_setting, tables["verdict"].role)) == {"single": "primary",
                                                                                   "multi": "secondary"}
    assert set(tables["window_summary"].path) == {"decide", "wrapper"}


def test_load_launches_reads_every_launch_and_checks_cells(tmp_path):
    main = {"launches": 2, "output": str(tmp_path / "latency_seed{seed}_launch{launch}.csv"), "raw_output": "unused"}
    table = rows()
    for launch, group in table.groupby("launch"):
        group.to_csv(tmp_path / f"latency_seed0_launch{launch}.csv", index=False)
    assert len(latency_h3.load_launches(main, 0)) == len(table)
    table[table.launch == 2].iloc[1:].to_csv(tmp_path / "latency_seed0_launch2.csv", index=False)
    with pytest.raises(ValueError, match="same cells"):
        latency_h3.load_launches(main, 0)


def test_load_launches_needs_every_launch(tmp_path):
    main = {"launches": 2, "output": str(tmp_path / "latency_seed{seed}_launch{launch}.csv"), "raw_output": "unused"}
    rows(launches=(1,)).to_csv(tmp_path / "latency_seed0_launch1.csv", index=False)
    with pytest.raises(FileNotFoundError):
        latency_h3.load_launches(main, 0)
