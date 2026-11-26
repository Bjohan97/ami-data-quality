"""KPIs, reconciliation and legacy-mode regression (matrix sections G-I: MIS-03, KPI-*, XCK-*, REG-*).

Synthetic data only. Expected values are computed by hand in the comments.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.config import Settings, load_installation
from ami_dq.coverage import BORDER_CONFIRMED
from ami_dq.kpi import (UNMAPPED, attribute_differences, check_invariants, headline, kpi_legacy, kpi_new)
from ami_dq.reconcile import LP1_LP2_MISMATCH, interval_daily, presence, reconcile
from ami_dq.schema import Profile

from pipeline_helpers import INSTR, INTERVAL, REGISTER, coverage, day_rows, frame_from

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
FULL = range(96)
GROUPS = pd.DataFrame({"meter_id": ["MTR-0001", "MTR-0002", "MTR-0003"], "dcu_id": ["DCU-A"] * 3})


def new_kpi(frame, schema, groups=None, col=None, roster=None, settings=None, **kw):
    md, days = coverage(frame, schema, settings=settings, roster=roster, **kw)
    return kpi_new(md, days, groups, col)


# --- KPI ------------------------------------------------------------------------------------

def three_meters(second=None, third_rows=True):
    recs = day_rows("MTR-0001", "05/01/2026", FULL)
    recs += second if second is not None else day_rows("MTR-0002", "05/01/2026", range(48))
    if third_rows:
        recs += day_rows("MTR-0003", "06/01/2026", [0])              # in roster, nothing on 05/01
    return recs


def kpi_day(k, day="2026-01-05", group="DCU-A"):
    return k[(k.group == group) & (k.local_date == pd.Timestamp(day))].iloc[0]


def test_KPI_01_read_equiv_and_pct():
    k = kpi_day(new_kpi(frame_from(three_meters(), INTERVAL), INTERVAL, GROUPS, "dcu_id"))
    assert (k.meters, k.read_equiv, k.read_pct) == (3, 1.5, 50.0)     # (96 + 48 + 0) / 96 ; / 3


def test_KPI_02_valid_excludes_invalid_slots():
    second = day_rows("MTR-0002", "05/01/2026", range(38)) + day_rows("MTR-0002", "05/01/2026", range(38, 48), "-1")
    k = kpi_day(new_kpi(frame_from(three_meters(second), INTERVAL), INTERVAL, GROUPS, "dcu_id"))
    assert k.read_equiv == 1.5
    assert k.valid_equiv == pytest.approx((96 + 38) / 96)
    assert k.valid_pct == pytest.approx((96 + 38) / 96 / 3 * 100)


def test_KPI_03_null_values_are_received_but_not_read():
    recs = day_rows("MTR-0001", "05/01/2026", range(90)) + day_rows("MTR-0001", "05/01/2026", range(90, 96), None)
    k = new_kpi(frame_from(recs, INTERVAL), INTERVAL).iloc[0]
    assert (k.received_equiv, k.read_equiv, k.valid_equiv) == (1.0, 0.9375, 0.9375)


def test_KPI_04_conflicts_are_read_but_not_valid():
    recs = day_rows("MTR-0001", "05/01/2026", FULL) + day_rows("MTR-0001", "05/01/2026", [10, 11], "0.2")
    k = new_kpi(frame_from(recs, INTERVAL), INTERVAL).iloc[0]
    assert (k.received, k.non_null, k.valid, k.conflict) == (96, 96, 94, 2)
    assert k.conflict_equiv == pytest.approx(2 / 96)


def test_KPI_05_suspect_values_are_read_but_not_valid():
    recs = [dict(meter_id="MTR-0001", ts=f"05/01/2026 {h:02d}:00", current_l1="5", relay_state="1") for h in range(21)]
    recs += [dict(meter_id="MTR-0001", ts=f"05/01/2026 {h:02d}:00", current_l1="23.4", relay_state="0") for h in range(21, 24)]
    k = new_kpi(frame_from(recs, INSTR), INSTR).iloc[0]
    assert (k.read_equiv, k.valid_equiv, k.suspect_equiv) == (1.0, 21 / 24, 3 / 24)


def test_KPI_06_meter_without_group_is_explicit_in_new_mode_only():
    recs = day_rows("MTR-0001", "05/01/2026", FULL) + day_rows("MTR-0099", "05/01/2026", FULL)
    f = frame_from(recs, INTERVAL)
    new = new_kpi(f, INTERVAL, GROUPS, "dcu_id")
    assert set(new.group) == {"DCU-A", UNMAPPED}
    leg = kpi_legacy(f, Profile.INTERVAL, "kwh_import", GROUPS, "dcu_id")
    assert set(leg.group) == {"DCU-A"}


def mixed_dataset():
    recs = three_meters()
    recs += day_rows("MTR-0001", "05/01/2026", [10])                      # exact duplicate
    recs += day_rows("MTR-0002", "05/01/2026", [48], "-1")                # invalid
    recs += day_rows("MTR-0002", "05/01/2026", [49], None)                # null
    recs += day_rows("MTR-0001", "05/01/2026", [20], "0.3")               # conflict
    return recs


def test_KPI_07_invariants_hold():
    k = new_kpi(frame_from(mixed_dataset(), INTERVAL), INTERVAL, GROUPS, "dcu_id")
    check_invariants(k)
    broken = k.copy()
    broken.loc[0, "valid"] = broken.loc[0, "non_null"] + 1
    with pytest.raises(AssertionError):
        check_invariants(broken)


def test_KPI_08_duplicating_every_row_changes_nothing():
    recs = mixed_dataset()
    a = new_kpi(frame_from(recs, INTERVAL), INTERVAL, GROUPS, "dcu_id")
    b = new_kpi(frame_from(recs + recs, INTERVAL), INTERVAL, GROUPS, "dcu_id")
    pd.testing.assert_frame_equal(a, b)


def test_KPI_09_row_order_changes_nothing():
    recs = mixed_dataset()
    rng = np.random.default_rng(7)
    shuffled = [recs[i] for i in rng.permutation(len(recs))]
    a = new_kpi(frame_from(recs, INTERVAL), INTERVAL, GROUPS, "dcu_id")
    b = new_kpi(frame_from(shuffled, INTERVAL), INTERVAL, GROUPS, "dcu_id")
    pd.testing.assert_frame_equal(a, b)


def test_KPI_10_fall_back_day_in_madrid():
    times = list(pd.date_range("2026-10-25 00:00", "2026-10-25 23:45", freq="15min"))
    times += [t for t in times if t.hour == 2]
    times.sort()
    recs = [dict(meter_id="MTR-0001", ts=t.strftime("%d/%m/%Y %H:%M"), kwh_import=str(0.1 + i / 1000))
            for i, t in enumerate(times)]
    s = Settings(timezone="Europe/Madrid")
    k = new_kpi(frame_from(recs, INTERVAL, s), INTERVAL, settings=s).iloc[0]
    assert (k.expected_slots, k.received, k.read_equiv) == (100, 100, 1.0)


def border_fleet():
    recs = []
    for m in ("MTR-0001", "MTR-0002", "MTR-0003"):
        for d in ("04/01/2026", "05/01/2026"):
            recs += day_rows(m, d, FULL)
        recs += day_rows(m, "06/01/2026", [0])
    return recs


def test_KPI_11_border_day_is_kept_in_the_table_but_not_in_the_headline():
    k = new_kpi(frame_from(border_fleet(), INTERVAL), INTERVAL, GROUPS, "dcu_id")
    assert k[k.local_date == pd.Timestamp("2026-01-06")].iloc[0].day_class == BORDER_CONFIRMED
    h = headline(k).iloc[0]
    assert (h.days, h.read_pct, h.excluded_days) == (2, 100.0, "2026-01-06")


def test_KPI_11b_headline_without_excluded_days():
    # regression for a real-data finding: headline() failed when no day was excluded
    k = new_kpi(frame_from(day_rows("MTR-0001", "05/01/2026", FULL), INTERVAL), INTERVAL)
    h = headline(k).iloc[0]
    assert (h.days, h.read_pct, h.excluded_days) == (1, 100.0, "")


def test_KPI_12_every_legacy_difference_is_attributed():
    s = Settings(timezone="America/Lima")
    lp3 = []
    for m in ("MTR-0001", "MTR-0002"):
        lp3 += [dict(meter_id=m, ts=f"{d}/01/2026 {h:02d}:00", current_l1="5", relay_state="1")
                for d in ("04", "05") for h in range(24)]
        lp3 += [dict(meter_id=m, ts="06/01/2026 00:00", current_l1="5", relay_state="1")]   # border day
    lp3 += [dict(meter_id="MTR-0001", ts=f"05/01/2026 10:{mm}", current_l1="5", relay_state="1") for mm in ("15", "30", "45")]
    lp3 += [dict(meter_id="CIR-0001", ts=f"05/01/2026 {h:02d}:00", current_l1="5", relay_state="1") for h in range(24)]
    lp3 += [dict(meter_id="MTR-0099", ts=f"05/01/2026 {h:02d}:00", current_l1="5", relay_state="1") for h in range(24)]
    groups = pd.DataFrame({"meter_id": ["MTR-0001", "MTR-0002", "CIR-0001"], "dcu_id": ["DCU-A"] * 3})
    f = frame_from(lp3, INSTR, s)
    new = new_kpi(f, INSTR, groups, "dcu_id")
    leg = kpi_legacy(f, Profile.INSTRUMENTATION, "current_l1", groups, "dcu_id", series_prefix="MTR")
    diff = attribute_differences(f, Profile.INSTRUMENTATION, "current_l1", new, leg, groups, "dcu_id", "MTR")
    other = diff[diff.reason == "OTHER"]
    assert (other.contribution == 0).all()
    got = diff.groupby("reason")["contribution"].sum().round(6).to_dict()
    assert got["SUBHOURLY_ROWS"] == round(3 / 24, 6)
    assert got["SERIES_FILTER"] == -1.0                      # 24 CIR slots / 24
    assert got["UNMAPPED"] == -1.0                           # MTR-0099
    assert BORDER_CONFIRMED in set(diff.reason)


def test_legacy_window_attribution():
    recs = day_rows("MTR-0001", "05/01/2026", FULL) + day_rows("MTR-0001", "06/01/2026", FULL)
    f = frame_from(recs, INTERVAL)
    w = (None, pd.Timestamp("2026-01-06"))
    new = new_kpi(f, INTERVAL)
    leg = kpi_legacy(f, Profile.INTERVAL, "kwh_import", window=w)
    diff = attribute_differences(f, Profile.INTERVAL, "kwh_import", new, leg, window=w)
    assert diff.groupby("reason")["contribution"].sum().round(6).to_dict()["WINDOW"] == -1.0
    assert (diff[diff.reason == "OTHER"].contribution == 0).all()
    w2 = (pd.Timestamp("2026-01-06"), None)
    assert kpi_legacy(f, Profile.INTERVAL, "kwh_import", window=w2)["count"].tolist() == [96]


def test_expected_slots_attribution_in_a_dst_zone():
    times = [t for t in pd.date_range("2026-03-29 00:00", "2026-03-29 23:45", freq="15min") if t.hour != 2]
    recs = [dict(meter_id="MTR-0001", ts=t.strftime("%d/%m/%Y %H:%M"), kwh_import="0.1") for t in times]
    s = Settings(timezone="Europe/Madrid")
    f = frame_from(recs, INTERVAL, s)
    new = new_kpi(f, INTERVAL, settings=s)
    leg = kpi_legacy(f, Profile.INTERVAL, "kwh_import")
    diff = attribute_differences(f, Profile.INTERVAL, "kwh_import", new, leg)
    assert new.iloc[0].read_equiv == 1.0 and leg.iloc[0].legacy_equiv == pytest.approx(92 / 96)
    assert diff.groupby("reason")["contribution"].sum()["EXPECTED_SLOTS"] == pytest.approx(92 / 96 - 1)


# --- XCK / MIS-03 -------------------------------------------------------------------------

def recon_case(lp1_kwh_per_slot, reg_values, reg_days=("05", "06"), lp1_days=("05",)):
    lp1 = []
    for d in lp1_days:
        lp1 += day_rows("MTR-0001", f"{d}/01/2026", FULL, str(lp1_kwh_per_slot))
    f1 = frame_from(lp1, INTERVAL)
    md, _ = coverage(f1, INTERVAL)
    daily = interval_daily(f1, md)
    reg = [dict(meter_id="MTR-0001", ts=f"{d}/01/2026", kwh_total=str(v)) for d, v in zip(reg_days, reg_values)]
    return reconcile(frame_from(reg, REGISTER), daily, Settings().reconciliation)


def test_XCK_01_register_delta_matches_interval_energy():
    f, t = recon_case(2.1 / 96, [1000.0, 1002.1])
    assert t.iloc[0].status == "OK" and t.iloc[0].interval_kwh == pytest.approx(2.1)
    assert (f["kwh_total_q"] == codes.VALID).all()


def test_XCK_02_mismatch_is_a_warning_on_the_next_reading():
    f, t = recon_case(1.5 / 96, [1000.0, 1002.1])
    assert t.iloc[0].status == "MISMATCH"
    assert f.iloc[1].kwh_total_q == codes.VALID_WITH_WARNING and LP1_LP2_MISMATCH in f.iloc[1].kwh_total_reasons
    assert f.iloc[0].kwh_total_q == codes.VALID


def test_MIS_03_missing_register_day_is_compared_over_two_days():
    f, t = recon_case(1.0 / 96, [1000.0, 1002.0], reg_days=("05", "07"), lp1_days=("05", "06"))
    r = t.iloc[0]
    assert (r.span_days, r.note, r.status) == (2, "MULTI_DAY_DELTA", "OK")
    reg = [dict(meter_id="MTR-0001", ts=f"{d}/01/2026", kwh_total=v) for d, v in (("05", "1000"), ("07", "1002"))]
    md, _ = coverage(frame_from(reg, REGISTER), REGISTER)
    assert md.set_index("local_date").loc[pd.Timestamp("2026-01-06"), "state"] == "MISSING"


def test_reconciliation_needs_complete_interval_days():
    f, t = recon_case(1.0 / 96, [1000.0, 1002.0], reg_days=("05", "07"), lp1_days=("05",))
    assert t.empty


def test_presence_across_profiles():
    a = frame_from(day_rows("MTR-0001", "05/01/2026", [0]), INTERVAL)
    b = frame_from([dict(meter_id="MTR-0002", ts="05/01/2026", kwh_total="1")], REGISTER)
    p = presence({"interval": a, "register": b})
    assert p[["meter_id", "in_interval", "in_register"]].values.tolist() == [["MTR-0001", True, False],
                                                                             ["MTR-0002", False, True]]
    assert presence({}).empty


# --- REG: legacy-mode regression ------------------------------------------------------------

def reg01_dataset():
    """3 meters, 04-06/01; 06/01 is a border day (00:00 only).
    MTR-0001 full / full / 1 ; MTR-0002 full + exact duplicate / full with one null / 1 ;
    MTR-0003 slots 0-47 / full / 1."""
    recs = []
    recs += day_rows("MTR-0001", "04/01/2026", FULL) + day_rows("MTR-0001", "05/01/2026", FULL)
    recs += day_rows("MTR-0002", "04/01/2026", FULL) + day_rows("MTR-0002", "04/01/2026", [10])
    recs += day_rows("MTR-0002", "05/01/2026", [s for s in FULL if s != 20]) + day_rows("MTR-0002", "05/01/2026", [20], None)
    recs += day_rows("MTR-0003", "04/01/2026", range(48)) + day_rows("MTR-0003", "05/01/2026", FULL)
    for m in ("MTR-0001", "MTR-0002", "MTR-0003"):
        recs += day_rows(m, "06/01/2026", [0])
    return recs


def reg01_tables(settings=None):
    f = frame_from(reg01_dataset(), INTERVAL, settings)
    leg = kpi_legacy(f, Profile.INTERVAL, "kwh_import", GROUPS, "dcu_id")
    new = new_kpi(f, INTERVAL, GROUPS, "dcu_id", settings=settings)
    return f, leg, new


def test_REG_01_legacy_interval_kpi_by_hand():
    _, leg, new = reg01_tables()
    # 04/01: 96 + 96 + 48 = 240 ; 05/01: 96 + 95 + 96 = 287 ; 06/01: 3
    assert leg["count"].tolist() == [240, 287, 3]
    assert leg["legacy_equiv"].tolist() == [2.5, 287 / 96, 3 / 96]
    assert new["read_equiv"].tolist() == [2.5, 287 / 96, 3 / 96]        # same criterion per day
    assert new["day_class"].tolist()[-1] == BORDER_CONFIRMED


def test_REG_02_legacy_counts_subhourly_rows_of_the_hourly_profile():
    recs = [dict(meter_id="MTR-0001", ts=f"05/01/2026 {h:02d}:{mm:02d}", current_l1="5", relay_state="1")
            for h in range(24) for mm in (0, 15, 30, 45)]
    f = frame_from(recs, INSTR)
    assert kpi_legacy(f, Profile.INSTRUMENTATION, "current_l1")["legacy_equiv"].tolist() == [4.0]   # 96 / 24
    assert new_kpi(f, INSTR)["read_equiv"].tolist() == [1.0]                                    # 24 / 24


def test_REG_03_legacy_register_kpi_with_metadata_duplicate_and_series_filter():
    from dataclasses import replace

    schema = replace(REGISTER, columns={**REGISTER.columns, "supply_id": "supply_id"})
    recs = [dict(meter_id="MTR-0001", ts="05/01/2026", kwh_total="100", supply_id_raw="S-1"),
            dict(meter_id="MTR-0001", ts="05/01/2026", kwh_total="100", supply_id_raw="S-0000002"),
            dict(meter_id="CIR-0001", ts="05/01/2026", kwh_total="50", supply_id_raw="S-3")]
    f = frame_from(recs, schema)
    assert kpi_legacy(f, Profile.REGISTER, "kwh_total", series_prefix="MTR")["count"].tolist() == [1]
    assert kpi_legacy(f, Profile.REGISTER, "kwh_total")["count"].tolist() == [2]


def _snapshot(leg, new):
    a = leg.assign(local_date=leg.local_date.dt.strftime("%Y-%m-%d"))
    b = new.assign(local_date=new.local_date.dt.strftime("%Y-%m-%d"))
    return (a.to_csv(index=False, float_format="%.10g", lineterminator="\n"),
            b.to_csv(index=False, float_format="%.10g", lineterminator="\n"))


def test_REG_04_golden_snapshot():
    _, leg, new = reg01_tables()
    got_leg, got_new = _snapshot(leg, new)
    # Updating the golden files requires an explicit, reviewed commit (see tests/golden/README.md)
    assert got_leg == (GOLDEN / "reg01_legacy_kpi.csv").read_text(encoding="utf-8")
    assert got_new == (GOLDEN / "reg01_new_kpi.csv").read_text(encoding="utf-8")


def test_REG_05_determinism():
    assert _snapshot(*reg01_tables()[1:]) == _snapshot(*reg01_tables()[1:])


def test_REG_06_example_configuration_reproduces_the_legacy_results():
    s = load_installation(ROOT / "config" / "installation.example.toml")
    _, leg, _ = reg01_tables(s)
    assert leg["count"].tolist() == [240, 287, 3]
    assert s.kpi.legacy_series_prefix == ""
