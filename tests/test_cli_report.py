"""Command line and output files. Synthetic data only."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ami_dq import __version__
from ami_dq.cli import main

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "config" / "installation.example.toml")
CMAP = str(ROOT / "config" / "column_map.example.toml")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    assert main(["synthetic", "--out", str(d)]) == 0
    return d


def run_args(data, out, *extra):
    return ["run", "--config", CONFIG, "--column-map", CMAP,
            "--interval", str(data / "interval_profile.csv"), "--register", str(data / "register_profile.csv"),
            "--instrumentation", str(data / "instrumentation_profile.csv"),
            "--groups", str(data / "meter_groups.csv"), "--group-col", "dcu_id", "--out", str(out), *extra]


def test_run_writes_every_output_and_a_manifest(data, tmp_path):
    out = tmp_path / "out"
    assert main(run_args(data, out, "--legacy", "--excel")) == 0
    names = {p.name for p in out.iterdir()}
    for prof in ("interval", "register", "instrumentation"):
        for t in ("readings", "rejected_rows", "issues", "duplicates", "conflicts", "limits", "meter_days",
                  "day_class", "kpi", "kpi_headline", "kpi_legacy", "kpi_diff_legacy_vs_new"):
            assert f"{t}_{prof}.csv" in names, (t, prof)
    assert {"register_segments_register.csv", "supply_resolution.csv", "reconciliation.csv", "summary.xlsx",
            "run_manifest.json"} <= names
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["version"] == __version__ and len(m["settings_sha256"]) == 64
    assert m["inputs"]["interval_profile"][0]["file"] == "interval_profile.csv"
    assert len(m["inputs"]["interval_profile"][0]["sha256"]) == 64
    assert m["row_counts"]["readings_interval"] == 7975
    diff = pd.read_csv(out / "kpi_diff_legacy_vs_new_instrumentation.csv")
    assert (diff.loc[diff.reason == "OTHER", "contribution"] == 0).all()
    assert "SUBHOURLY_ROWS" in set(diff.reason)
    xl = pd.ExcelFile(out / "summary.xlsx")
    assert "interval_headline" in xl.sheet_names


def test_outputs_are_byte_identical_between_runs(data, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(run_args(data, a, "--legacy")) == 0
    assert main(run_args(data, b, "--legacy")) == 0
    csvs = sorted(p.name for p in a.glob("*.csv"))
    assert csvs and csvs == sorted(p.name for p in b.glob("*.csv"))
    for name in csvs:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    ma, mb = (json.loads((x / "run_manifest.json").read_text(encoding="utf-8")) for x in (a, b))
    assert ma["settings_sha256"] == mb["settings_sha256"] and ma["inputs"] == mb["inputs"]


def test_dates_are_written_as_iso_text(data, tmp_path):
    out = tmp_path / "out"
    main(run_args(data, out))
    k = pd.read_csv(out / "kpi_interval.csv", dtype=str)
    assert k["local_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    r = pd.read_csv(out / "readings_interval.csv", dtype=str, nrows=5)
    assert r["ts_local"].str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}").all()


def test_window_and_manifest_options(data, tmp_path):
    out = tmp_path / "out"
    assert main(run_args(data, out, "--window-start", "2026-01-05", "--window-end", "2026-01-11",
                         "--manifest-end", "2026-01-11 00:15")) == 0
    days = pd.read_csv(out / "day_class_interval.csv")
    assert days["local_date"].min() == "2026-01-05"


def test_single_profile_without_groups(data, tmp_path):
    out = tmp_path / "out"
    args = ["run", "--config", CONFIG, "--column-map", CMAP, "--register", str(data / "register_profile.csv"),
            "--out", str(out)]
    assert main(args) == 0
    assert not (out / "reconciliation.csv").exists()
    assert pd.read_csv(out / "kpi_register.csv")["group"].unique().tolist() == ["ALL"]


@pytest.mark.parametrize("mutate", ["no_profiles", "bad_group_col", "bad_config", "missing_file", "bad_section"])
def test_errors_exit_with_code_2(data, tmp_path, mutate, capsys):
    args = run_args(data, tmp_path / "out")
    if mutate == "no_profiles":
        args = ["run", "--config", CONFIG, "--column-map", CMAP, "--out", str(tmp_path / "o")]
    elif mutate == "bad_group_col":
        args[args.index("dcu_id")] = "nope"
    elif mutate == "bad_config":
        bad = tmp_path / "bad.toml"
        bad.write_text('[installation]\ntimezone = "Mars/Base"\n', encoding="utf-8")
        args[args.index(CONFIG)] = str(bad)
    elif mutate == "missing_file":
        args[args.index("--interval") + 1] = str(tmp_path / "missing.csv")
    elif mutate == "bad_section":
        cm = tmp_path / "cm.toml"
        cm.write_text('[interval_profile]\ndate_format = "%d/%m/%Y %H:%M"\n[interval_profile.columns]\n'
                      'meter_id = "meter_serial"\nts = "interval_start"\nkwh_import = "active_import_kwh"\n',
                      encoding="utf-8")
        args[args.index(CMAP)] = str(cm)                 # no register / instrumentation sections
    assert main(args) == 2
    assert "error:" in capsys.readouterr().err


def test_python_dash_m_entry_point(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "ami_dq", "synthetic", "--out", str(tmp_path), "--meters", "12",
                        "--days", "6"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "interval_profile.csv").exists()


def test_synthetic_with_too_few_days_is_a_clean_error(tmp_path, capsys):
    assert main(["synthetic", "--out", str(tmp_path), "--days", "2"]) == 2
    assert "at least 12 meters and 6 days" in capsys.readouterr().err
    assert main(["synthetic", "--out", str(tmp_path), "--days", "2", "--no-anomalies"]) == 0
