import pytest
import yaml

from mi_latency.cli import load_run, load_run_args, parse_args


def test_parse_args_config_and_seed():
    args = parse_args("Doc line.\nMore.", ["--config", "c.yaml", "--seed", "7"])
    assert (args.config, args.seed) == ("c.yaml", 7)


@pytest.mark.parametrize("argv", [["--config", "c.yaml"], ["--seed", "1"], [], ["--config", "c.yaml", "--seed", "x"]])
def test_parse_args_requires_config_and_integer_seed(argv):
    with pytest.raises(SystemExit):
        parse_args(None, argv)


def test_load_run_returns_config_seed_and_provenance(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"dataset": {"name": "X"}}), encoding="utf-8")
    config, seed, provenance = load_run(None, ["--config", str(path), "--seed", "3"])
    assert config == {"dataset": {"name": "X"}}
    assert seed == 3
    assert {"seed", "config", "git_commit", "git_dirty", "python"} <= set(provenance)
    assert provenance["seed"] == 3
    for package in ("torch", "braindecode", "skorch", "mne", "pyriemann", "scikit-learn", "moabb", "numpy"):
        assert provenance[f"pkg_{package}"] not in ("", None, "not installed"), package


def add_flag(parser):
    parser.add_argument("--flag", action="store_true")


def test_script_options_are_added_and_config_seed_stay_required():
    args = parse_args(None, ["--config", "c.yaml", "--seed", "1", "--flag"], add_flag)
    assert args.flag and args.seed == 1
    assert not parse_args(None, ["--config", "c.yaml", "--seed", "1"], add_flag).flag
    with pytest.raises(SystemExit):
        parse_args(None, ["--flag"], add_flag)
    with pytest.raises(SystemExit):  # unknown without the script's options
        parse_args(None, ["--config", "c.yaml", "--seed", "1", "--flag"])


def test_load_run_args_returns_the_parsed_options(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"a": 1}), encoding="utf-8")
    config, seed, provenance, args = load_run_args(None, ["--config", str(path), "--seed", "2", "--flag"], add_flag)
    assert config == {"a": 1} and seed == 2 and args.flag
    assert provenance["seed"] == 2
