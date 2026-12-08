"""The fixed-epoch sensitivity config differs from the primary deep config only in its stated changes."""

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts.run_offline import seeded_outputs

PRIMARY = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
FIXED_EPOCHS = load_config(REPO_ROOT / "configs" / "deep_2a_fixed_epochs.yaml")
FIXED_EPOCHS_DECODER_CHANGES = {"validation_runs": 0, "patience": None, "drop_last": False, "recompute_bn": True}
PRIMARY_ONLY_SECTIONS = {"pilot", "learning_curve", "eog_regression", "figures"}  # reused from the primary models
OUTPUT_KEYS = {"output", "predictions", "runs_output", "summary_output", "output_dir"}


def test_shared_sections_are_identical():
    for section in ("dataset", "preprocessing", "windows", "artifacts", "evaluation"):
        assert FIXED_EPOCHS[section] == PRIMARY[section], section


def test_sections_are_the_primary_ones_minus_the_primary_only_ones():
    assert set(FIXED_EPOCHS) == set(PRIMARY) - PRIMARY_ONLY_SECTIONS


def test_decoders_differ_only_by_the_fixed_epochs_changes():
    assert set(FIXED_EPOCHS["decoders"]) == set(PRIMARY["decoders"])
    for name, primary in PRIMARY["decoders"].items():
        assert FIXED_EPOCHS["decoders"][name] == primary | FIXED_EPOCHS_DECODER_CHANGES, name


def test_run_sections_differ_only_in_output_paths_and_never_overwrite_primary():
    for section in ("offline", "checkpoint_report", "statistics"):
        same = {k: v for k, v in PRIMARY[section].items() if k not in OUTPUT_KEYS}
        assert {k: v for k, v in FIXED_EPOCHS[section].items() if k not in OUTPUT_KEYS} == same, section
        for key in OUTPUT_KEYS & set(PRIMARY[section]):
            assert FIXED_EPOCHS[section][key] != PRIMARY[section][key]
            assert "fixed_epochs" in FIXED_EPOCHS[section][key]
    for seed in FIXED_EPOCHS["offline"]["seeds"]:
        assert not set(seeded_outputs(FIXED_EPOCHS["offline"], seed)) & set(seeded_outputs(PRIMARY["offline"], seed))
