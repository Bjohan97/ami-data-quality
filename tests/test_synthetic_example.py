"""The synthetic example dataset: every injected anomaly must be detected with the documented
code, and nothing else may be flagged as invalid. Synthetic data only."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.config import load_installation
from ami_dq.coverage import BORDER_CONFIRMED, MISSING, NORMAL, PARTIAL
from ami_dq.limits import load_meter_groups
from ami_dq.pipeline import process_batch
from ami_dq.schema import Profile, load_column_map
from ami_dq.synthetic import generate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate(out)
    files = {Profile.INTERVAL: out / "interval_profile.csv", Profile.REGISTER: out / "register_profile.csv",
             Profile.INSTRUMENTATION: out / "instrumentation_profile.csv"}
    settings = load_installation(ROOT / "config" / "installation.example.toml")
    schemas = load_column_map(ROOT / "config" / "column_map.example.toml")
    groups = load_meter_groups(out / "meter_groups.csv")
    res = process_batch(files, schemas, settings, groups=groups, group_col="dcu_id")
    return res, json.loads((out / "anomalies.json").read_text(encoding="utf-8")), out


def rows(res, prof, meter, ts_prefix):
    f = res.profiles[prof].frame
    return f[(f.meter_id == meter) & f.ts.str.startswith(ts_prefix)]


def test_generator_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a)
    generate(b)
    for name in ("interval_profile.csv", "register_profile.csv", "instrumentation_profile.csv", "anomalies.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_generator_labels_data_as_synthetic(run):
    _, anomalies, _ = run
    assert "SYNTHETIC" in anomalies["note"] and len(anomalies["anomalies"]) == 13


def test_generator_needs_enough_meters(tmp_path):
    with pytest.raises(ValueError):
        generate(tmp_path, n_meters=5)
    assert generate(tmp_path, n_meters=3, n_days=2, inject_anomalies=False)["anomalies"] == 0


def test_A01_exact_duplicate(run):
    res, *_ = run
    r = rows(res, Profile.INTERVAL, "MTR-0001", "05/01/2026 10:15")
    assert r.row_status.tolist() == [codes.ACCEPTED, codes.REJECTED]
    assert r.row_reasons.iloc[1] == codes.DUP_EXACT


def test_A02_A03_missing_slots_and_missing_day(run):
    res, *_ = run
    md = res.profiles[Profile.INTERVAL].meter_days.set_index(["meter_id", "local_date"])
    a02 = md.loc[("MTR-0002", pd.Timestamp("2026-01-05"))]
    assert (a02.state, a02.received, a02.longest_gap) == (PARTIAL, 90, 6)
    assert md.loc[("MTR-0003", pd.Timestamp("2026-01-06")), "state"] == MISSING


def test_A04_negative_energy(run):
    res, *_ = run
    r = rows(res, Profile.INTERVAL, "MTR-0004", "07/01/2026 18:00").iloc[0]
    assert (r.kwh_import_q, r.kwh_import_reasons) == (codes.INVALID, "NEGATIVE_ENERGY")


def test_A05_metadata_duplicates_and_supply_resolution(run):
    res, *_ = run
    f = res.profiles[Profile.REGISTER].frame
    m5 = f[f.meter_id == "MTR-0005"]
    assert (m5.row_reasons == codes.DUP_METADATA).sum() == 8
    s = res.supply_resolution.set_index("meter_id").loc["MTR-0005"]
    assert (s.supply_id_selected, s.selection_method, s.flag) == ("S-0005", codes.METHOD_CROSS_PROFILE,
                                                                  codes.SUPPLY_RESOLVED)
    assert "S-9005" in s.supply_ids_observed


def test_A06_A07_reset_and_spike(run):
    res, *_ = run
    assert "REGISTER_RESET" in rows(res, Profile.REGISTER, "MTR-0006", "08/01/2026").iloc[0].kwh_total_reasons
    r = rows(res, Profile.REGISTER, "MTR-0007", "06/01/2026").iloc[0]
    assert (r.kwh_total_q, r.kwh_total_reasons) == (codes.INVALID, "REGISTER_SPIKE")


def test_A08_tariff_sum(run):
    res, *_ = run
    r = rows(res, Profile.REGISTER, "MTR-0008", "05/01/2026").iloc[0]
    assert "TARIFF_SUM_MISMATCH" in r.kwh_total_reasons and r.kwh_total_q == codes.VALID_WITH_WARNING


def test_A09_relay_open(run):
    res, *_ = run
    r = res.profiles[Profile.INSTRUMENTATION].frame
    r = r[(r.meter_id == "MTR-0009") & r.ts.str.match(r"05/01/2026 1[0-2]:00")]
    assert len(r) == 3
    assert set(r.voltage_l1_reasons) == {"RELAY_OPEN_CODE"}
    assert set(r.frequency_q) == {codes.INVALID}
    assert set(r.current_l1_q) == {codes.SUSPECT}


def test_A10_frequency_sentinel(run):
    res, *_ = run
    r = rows(res, Profile.INSTRUMENTATION, "MTR-0010", "06/01/2026 08:00").iloc[0]
    assert (r.frequency_q, r.frequency_reasons) == (codes.INVALID, "SENTINEL_FFFF")


def test_A11_subhourly_rows(run):
    res, *_ = run
    r = rows(res, Profile.INSTRUMENTATION, "MTR-0011", "07/01/2026 14:")
    assert sorted(r.row_status.tolist()) == [codes.ACCEPTED] + [codes.UNSLOTTED] * 3


def test_A12_value_conflict_resolved_by_evidence(run):
    res, *_ = run
    c = res.profiles[Profile.REGISTER].conflicts
    assert len(c) == 1
    c = c.iloc[0]
    assert (c.meter_id, c.decision, c.decision_basis) == ("MTR-0012", codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC)


def test_A13_border_day(run):
    res, *_ = run
    for prof in (Profile.INTERVAL, Profile.INSTRUMENTATION):
        d = res.profiles[prof].days.set_index("local_date")["day_class"]
        assert d.loc[pd.Timestamp("2026-01-11")] == BORDER_CONFIRMED
        assert (d.drop(pd.Timestamp("2026-01-11")) == NORMAL).all()
    reg = res.profiles[Profile.REGISTER].days
    assert set(reg.day_class) == {NORMAL}


def test_no_other_value_is_invalid(run):
    """False-positive guard: the only INVALID values are the injected ones."""
    res, *_ = run
    # interval: A04 | register: A07 (the A12 candidate is a rejected row, not an invalid value)
    # instrumentation: A09 voltage x3 + frequency x3, A10 frequency x1
    expected = {Profile.INTERVAL: 1, Profile.REGISTER: 1, Profile.INSTRUMENTATION: 3 + 3 + 1}
    for prof, n in expected.items():
        f = res.profiles[prof].frame
        f = f[f.row_status != codes.REJECTED]
        q_cols = [c for c in f.columns if c.endswith("_q") and c != "ts_q"]
        assert int((f[q_cols] == codes.INVALID).sum().sum()) == n, prof


def test_reconciliation_ok_for_untouched_meters(run):
    res, *_ = run
    rec = res.reconciliation
    touched = {"MTR-0004", "MTR-0006", "MTR-0007", "MTR-0012"}
    clean = rec[~rec.meter_id.isin(touched)]
    assert len(clean) > 0 and (clean.status == "OK").all()


def test_kpi_by_dcu(run):
    res, *_ = run
    k = res.profiles[Profile.INTERVAL].kpi
    assert set(k.group) == {"DCU-A", "DCU-B"}
    day = k.set_index(["group", "local_date"])
    # A03: MTR-0003 (DCU-A) sends nothing on 06/01 -> 5 of 6 meters read
    assert day.loc[("DCU-A", pd.Timestamp("2026-01-06")), "read_pct"] == pytest.approx(500 / 6)
    # A02: 6 missing slots of MTR-0002 (DCU-B) on 05/01
    assert day.loc[("DCU-B", pd.Timestamp("2026-01-05")), "read_pct"] == pytest.approx((6 * 96 - 6) / 96 / 6 * 100)


def test_committed_example_is_reproducible(tmp_path):
    """The dataset in examples/synthetic is exactly what the generator produces."""
    generate(tmp_path)
    ex = ROOT / "examples" / "synthetic"
    for name in ("interval_profile.csv", "register_profile.csv", "instrumentation_profile.csv",
                 "meter_groups.csv", "anomalies.json"):
        assert (tmp_path / name).read_bytes().replace(b"\r\n", b"\n") == (ex / name).read_bytes().replace(b"\r\n", b"\n"), name
        assert b"\r\n" not in (tmp_path / name).read_bytes() or name == "meter_groups.csv"
