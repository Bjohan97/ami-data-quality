"""Missing records, coverage and day classes (matrix section G: MIS-*, BRD-*). Synthetic data only."""

import pandas as pd
import pytest

from ami_dq import coverage as C
from ami_dq.coverage import Manifest

from pipeline_helpers import INTERVAL, REGISTER, coverage, day_rows, frame_from

FULL = range(96)


def days_class(t):
    return dict(zip(t["local_date"].dt.strftime("%d/%m"), t["day_class"]))


# --- MIS ----------------------------------------------------------------------------------

def test_MIS_01_partial_day_coverage_and_longest_gap():
    slots = [s for s in FULL if not 40 <= s <= 45]                 # 10:00 - 11:15 missing
    md, _ = coverage(frame_from(day_rows("MTR-0001", "05/01/2026", slots), INTERVAL), INTERVAL)
    r = md.iloc[0]
    assert (r.received, r.received_cov, r.longest_gap, r.state) == (90, 0.9375, 6, C.PARTIAL)


def test_MIS_01b_gaps_at_the_start_and_end_of_the_day():
    md, _ = coverage(frame_from(day_rows("MTR-0001", "05/01/2026", range(3, 90)), INTERVAL), INTERVAL)
    assert md.iloc[0].longest_gap == 6                               # slots 90-95 missing at the end


def test_MIS_02_roster_meter_without_rows_is_missing():
    recs = day_rows("MTR-0001", "05/01/2026", FULL) + day_rows("MTR-0001", "06/01/2026", FULL) \
        + day_rows("MTR-0002", "05/01/2026", FULL)
    md, _ = coverage(frame_from(recs, INTERVAL), INTERVAL)
    r = md[(md.meter_id == "MTR-0002") & (md.local_date == pd.Timestamp("2026-01-06"))].iloc[0]
    assert (r.received, r.state, r.longest_gap) == (0, C.MISSING, 96)
    assert len(md) == 4                                              # 2 meters x 2 days


def test_complete_day():
    md, _ = coverage(frame_from(day_rows("MTR-0001", "05/01/2026", FULL), INTERVAL), INTERVAL)
    assert (md.iloc[0].state, md.iloc[0].longest_gap) == (C.COMPLETE, 0)


def test_explicit_roster_and_days():
    f = frame_from(day_rows("MTR-0001", "05/01/2026", FULL), INTERVAL)
    md, _ = coverage(f, INTERVAL, roster=["MTR-0001", "MTR-0009"], days=["2026-01-05", "2026-01-06"])
    assert len(md) == 4 and md["state"].value_counts().to_dict() == {C.MISSING: 3, C.COMPLETE: 1}


def test_empty_frame():
    f = frame_from(day_rows("MTR-0001", "05/01/2026 10:07", [0]), INTERVAL)   # every row rejected
    md, days = coverage(f, INTERVAL)
    assert md.empty and days.empty


# --- BRD ----------------------------------------------------------------------------------

METERS = ("MTR-0001", "MTR-0002", "MTR-0003")


def fleet(day_slots: dict):
    """day 'dd/mm/YYYY' -> slots (same for every meter) or per-meter list of slots."""
    recs = []
    for day, slots in day_slots.items():
        for i, m in enumerate(METERS):
            s = slots[i] if isinstance(slots, list) and slots and isinstance(slots[0], (list, range)) else slots
            recs += day_rows(m, day, s)
    return recs


def five_days(last=None, first=None, mid=None):
    d = {f"{n:02d}/01/2026": FULL for n in range(4, 9)}
    if first is not None:
        d["04/01/2026"] = first
    if mid is not None:
        d["06/01/2026"] = mid
    if last is not None:
        d["09/01/2026"] = last
    return d


def test_BRD_01_border_confirmed_by_structure():
    f = frame_from(fleet(five_days(last=[0])), INTERVAL)
    _, t = coverage(f, INTERVAL)
    assert days_class(t) == {"04/01": C.NORMAL, "05/01": C.NORMAL, "06/01": C.NORMAL, "07/01": C.NORMAL,
                             "08/01": C.NORMAL, "09/01": C.BORDER_CONFIRMED}
    assert t.iloc[-1].evidence == "STRUCTURAL"


def test_BRD_02_border_confirmed_by_manifest():
    f = frame_from(fleet(five_days(last=range(24))), INTERVAL)
    _, t = coverage(f, INTERVAL, manifest=Manifest(end=pd.Timestamp("2026-01-09 06:00")))
    assert (t.iloc[-1].day_class, t.iloc[-1].evidence) == (C.BORDER_CONFIRMED, "MANIFEST")


def test_BRD_03_gradual_stop_is_only_suspected():
    f = frame_from(fleet(five_days(last=[range(32), range(56), range(80)])), INTERVAL)
    _, t = coverage(f, INTERVAL)
    assert t.iloc[-1].day_class == C.BORDER_SUSPECTED


def test_BRD_04_bad_previous_day_prevents_confirmation():
    d = five_days(last=[0])
    d["08/01/2026"] = range(58)                                       # 0.60 coverage
    _, t = coverage(frame_from(fleet(d), INTERVAL), INTERVAL)
    assert days_class(t)["09/01"] == C.BORDER_SUSPECTED
    assert days_class(t)["08/01"] == C.NORMAL                         # 0.60 >= 0.50 low-coverage threshold


def test_BRD_05_sparse_data_prevents_confirmation():
    _, t = coverage(frame_from(fleet(five_days(last=range(0, 25, 2))), INTERVAL), INTERVAL)
    assert t.iloc[-1].density < 0.95 and t.iloc[-1].day_class == C.BORDER_SUSPECTED


def test_BRD_06_first_day_truncated():
    _, t = coverage(frame_from(fleet(five_days(first=range(48, 96))), INTERVAL), INTERVAL)
    assert (t.iloc[0].day_class, t.iloc[0].evidence) == (C.BORDER_CONFIRMED, "STRUCTURAL")


def test_BRD_06b_first_day_cut_by_manifest():
    _, t = coverage(frame_from(fleet(five_days(first=range(48, 96))), INTERVAL), INTERVAL,
                    manifest=Manifest(start=pd.Timestamp("2026-01-04 12:00")))
    assert t.iloc[0].evidence == "MANIFEST"


def test_BRD_07_interior_low_coverage_stays_visible():
    _, t = coverage(frame_from(fleet(five_days(mid=range(29))), INTERVAL), INTERVAL)   # 0.30
    assert days_class(t)["06/01"] == C.FLEET_LOW_COVERAGE


def test_BRD_08_interior_simultaneous_stop():
    _, t = coverage(frame_from(fleet(five_days(mid=range(40))), INTERVAL), INTERVAL)
    r = t[t.local_date == pd.Timestamp("2026-01-06")].iloc[0]
    assert (r.day_class, r.note) == (C.FLEET_LOW_COVERAGE, C.SIMULTANEOUS_STOP)


def test_BRD_09_complete_last_day_is_normal():
    _, t = coverage(frame_from(fleet(five_days()), INTERVAL), INTERVAL)
    assert set(t.day_class) == {C.NORMAL}


def test_BRD_10_register_profile_has_no_structural_border():
    recs = [dict(meter_id=m, ts=f"{d:02d}/01/2026", kwh_total=str(1000 + d)) for m in METERS for d in range(1, 6)]
    _, t = coverage(frame_from(recs, REGISTER), REGISTER)
    assert set(t.day_class) == {C.NORMAL}


def test_single_day_extract_cannot_be_confirmed():
    _, t = coverage(frame_from(fleet({"09/01/2026": [0]}), INTERVAL), INTERVAL)
    assert t.iloc[0].day_class == C.BORDER_SUSPECTED


def test_day_without_any_row_in_the_middle():
    d = five_days()
    del d["06/01/2026"]
    _, t = coverage(frame_from(fleet(d), INTERVAL), INTERVAL)
    r = t[t.local_date == pd.Timestamp("2026-01-06")].iloc[0]
    assert (r.fleet_median_cov, r.day_class) == (0.0, C.FLEET_LOW_COVERAGE)
