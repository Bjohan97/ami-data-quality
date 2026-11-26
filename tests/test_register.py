"""Cumulative registers: segmentation (SEG-*) and value conflicts (CNF-*). Synthetic data only.

Daily register readings of meter MTR-0001 in January 2026 unless stated otherwise.
"""

import numpy as np
import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.dedup import deduplicate
from ami_dq.rules.register import RegisterConfig, RegisterLimits, process_registers
from ami_dq.schema import Profile, ProfileSchema
from ami_dq.timegrid import assign_time
from ami_dq.variables import init_variables

from conftest import INTERVAL

LIMA, MADRID = "America/Lima", "Europe/Madrid"
REGS = ("kwh_total", "kwh_t1", "kwh_t2", "kwh_t3", "kvarh_pos")
REG = ProfileSchema(Profile.REGISTER, "%d/%m/%Y", columns={c: c for c in ("meter_id", "ts", *REGS)})


def d(n, month=1):
    return f"{n:02d}/{month:02d}/2026"


def run(records, cfg=None, limits=None, tz=LIMA, lp1=None, schema=REG):
    df = pd.DataFrame(records)
    for c in REGS:
        if c not in df.columns:
            df[c] = None
    df = df.astype({c: "object" for c in REGS})
    for c in REGS:
        df[c] = df[c].map(lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))
    df.insert(0, "src_row", range(1, len(df) + 1))
    df.insert(0, "src_file", "synthetic.csv")
    t = assign_time(df, schema, tz)
    t = init_variables(deduplicate(t, schema).frame, schema)
    return process_registers(t, schema, tz, cfg, limits, lp1)


def series(values, start=1, meter="MTR-0001", **kw):
    recs = [dict(meter_id=meter, ts=d(start + i), kwh_total=v) for i, v in enumerate(values) if v is not None]
    return run(recs, **kw)


def q(res, day, var="kwh_total", meter="MTR-0001"):
    f = res.frame
    row = f[(f.meter_id == meter) & (f.ts == day) & (f.row_status == codes.ACCEPTED)]
    assert len(row) == 1, row
    return row.iloc[0][f"{var}_q"], row.iloc[0][f"{var}_reasons"], row.iloc[0][var]


# ===================================================================================
# SEG — segmentation
# ===================================================================================

def test_SEG_01_monotonic_single_segment():
    res = series([100, 102, 105])
    assert [q(res, d(i))[0] for i in (1, 2, 3)] == [codes.VALID] * 3
    seg = res.segments[res.segments.register == "kwh_total"]
    assert len(seg) == 1 and seg.iloc[0].opened_by == codes.SEGMENT_START and seg.iloc[0].n_readings == 3


def test_SEG_02_reset_opens_a_segment():
    res = series([1250, 1252, 0, 2])
    assert q(res, d(3))[:2] == (codes.VALID_WITH_WARNING, codes.REGISTER_RESET)
    assert q(res, d(4))[0] == codes.VALID
    seg = res.segments[res.segments.register == "kwh_total"]
    assert seg["opened_by"].tolist() == [codes.SEGMENT_START, codes.REGISTER_RESET]
    assert seg["n_readings"].tolist() == [2, 2]


def test_SEG_03_single_decrease_is_invalid():
    res = series([1250, 1249, 1253])
    assert q(res, d(2))[:2] == (codes.INVALID, codes.REGISTER_DECREASE)
    assert len(res.segments[res.segments.register == "kwh_total"]) == 1
    assert q(res, d(3))[0] == codes.VALID


def test_SEG_04_single_spike_is_invalid():
    res = series([1250, 1900, 1253])
    assert q(res, d(2))[:2] == (codes.INVALID, codes.REGISTER_SPIKE)
    assert q(res, d(3))[0] == codes.VALID


def test_SEG_05_persistent_rollback_is_suspect_and_opens_a_segment():
    res = series([1250, 1252, 900, 902, 905])
    assert q(res, d(3))[:2] == (codes.SUSPECT, codes.REGISTER_ROLLBACK)
    assert q(res, d(4))[0] == codes.VALID
    seg = res.segments[res.segments.register == "kwh_total"]
    assert seg["opened_by"].tolist() == [codes.SEGMENT_START, codes.REGISTER_ROLLBACK]


def test_SEG_06_rollover_with_register_max():
    res = series([99998.5, 1.2], limits=RegisterLimits(register_max_kwh={"MTR-0001": 99999.999}))
    assert q(res, d(2))[:2] == (codes.VALID_WITH_WARNING, codes.REGISTER_ROLLOVER)
    assert res.segments["opened_by"].tolist()[-1] == codes.REGISTER_ROLLOVER


def test_SEG_07_without_register_max_a_drop_below_the_floor_is_a_reset():
    # Matrix value 1.2 adjusted to 0.8: with reset_floor_kwh = 1.0 the approved rule only
    # classifies drops to <= 1.0 kWh as resets (see SEG-07b for 1.2).
    res = series([99998.5, 0.8])
    assert q(res, d(2))[:2] == (codes.VALID_WITH_WARNING, codes.REGISTER_RESET)


def test_SEG_07b_without_register_max_a_drop_above_the_floor_is_a_rollback():
    res = series([99998.5, 1.2])
    assert q(res, d(2))[:2] == (codes.SUSPECT, codes.REGISTER_ROLLBACK)


MONO_60A = RegisterLimits(p_max_kw={"MTR-0001": 1 * 220 * 1.10 * 60 / 1000})   # 14.52 kW


def test_SEG_08_physically_impossible_increase_is_a_jump():
    res = series([1000, 1500], limits=MONO_60A)          # 500 > 14.52 * 24 = 348.48
    assert q(res, d(2))[:2] == (codes.INVALID, codes.REGISTER_JUMP)


def test_SEG_09_increase_over_a_missing_day_uses_elapsed_hours():
    res = series([1000, None, 1600], limits=MONO_60A)    # 600 < 14.52 * 48 = 696.96
    assert q(res, d(3))[0] == codes.VALID


def test_SEG_08b_jump_followed_by_the_new_level_opens_a_segment():
    res = series([1000, 1500, 1502], limits=MONO_60A)
    assert q(res, d(2))[:2] == (codes.INVALID, codes.REGISTER_JUMP)
    assert q(res, d(3))[0] == codes.VALID
    assert res.segments["opened_by"].tolist() == [codes.SEGMENT_START, codes.REGISTER_JUMP]


@pytest.mark.parametrize("tz, expected", [(LIMA, codes.INVALID), (MADRID, codes.VALID)])
def test_LIM_10_jump_limit_uses_the_real_length_of_the_day(tz, expected):
    # 25/10/2026 has 25 h in Madrid: 14.52 * 25 = 363.0 >= 355 ; in Lima 24 h: 348.48 < 355
    recs = [dict(meter_id="MTR-0001", ts=d(25, 10), kwh_total="1000"),
            dict(meter_id="MTR-0001", ts=d(26, 10), kwh_total="1355")]
    res = run(recs, limits=MONO_60A, tz=tz)
    assert q(res, d(26, 10))[0] == expected


def test_SEG_10_meter_replacement_is_a_separate_series():
    recs = [dict(meter_id="MTR-0001", ts=d(i), kwh_total=str(1240 + 2 * i)) for i in range(1, 6)]
    recs += [dict(meter_id="MTR-0002", ts=d(6), kwh_total="3"), dict(meter_id="MTR-0002", ts=d(7), kwh_total="5")]
    res = run(recs)
    assert (res.frame["kwh_total_q"] == codes.VALID).all()
    seg = res.segments[res.segments.register == "kwh_total"]
    assert seg.groupby("meter_id").size().to_dict() == {"MTR-0001": 1, "MTR-0002": 1}
    assert set(seg["opened_by"]) == {codes.SEGMENT_START}


def test_every_register_is_segmented_independently():
    recs = [dict(meter_id="MTR-0001", ts=d(1), kwh_total="100", kwh_t1="50"),
            dict(meter_id="MTR-0001", ts=d(2), kwh_total="102", kwh_t1="49"),
            dict(meter_id="MTR-0001", ts=d(3), kwh_total="104", kwh_t1="52")]
    res = run(recs)
    assert q(res, d(2), "kwh_total")[0] == codes.VALID
    assert q(res, d(2), "kwh_t1")[:2] == (codes.INVALID, codes.REGISTER_DECREASE)


def test_null_and_non_numeric_readings_are_not_part_of_the_series():
    recs = [dict(meter_id="MTR-0001", ts=d(1), kwh_total="100"),
            dict(meter_id="MTR-0001", ts=d(2), kwh_total="abc"),
            dict(meter_id="MTR-0001", ts=d(3), kwh_total=None),
            dict(meter_id="MTR-0001", ts=d(4), kwh_total="104")]
    res = run(recs)
    assert q(res, d(2))[:2] == (codes.INVALID, codes.NOT_NUMERIC)
    assert q(res, d(3))[0] == codes.NULL
    assert q(res, d(4))[0] == codes.VALID


# ===================================================================================
# CNF — value conflicts
# ===================================================================================

def conflict(values_d10, before=((9, 1248.100),), after=((11, 1252.600),), extra=(), **kw):
    """Anchor readings around a D10 conflict with the given candidate rows (dicts or totals)."""
    recs = [dict(meter_id="MTR-0001", ts=d(n), kwh_total=str(v)) for n, v in before]
    for c in values_d10:
        recs.append(dict(meter_id="MTR-0001", ts=d(10), **(c if isinstance(c, dict) else {"kwh_total": str(c)})))
    recs += [dict(meter_id="MTR-0001", ts=d(n), kwh_total=str(v)) for n, v in after]
    recs += list(extra)
    return run(recs, **kw)


def c10(res):
    t = res.conflicts
    assert len(t) >= 1
    return t[t.local_date == pd.Timestamp("2026-01-10")].iloc[0]


def kept10(res, var="kwh_total"):
    return q(res, d(10), var)


def test_CNF_01_one_coherent_candidate_with_two_anchors():
    res = conflict([1250.400, 1205.000])
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC)
    qv, reasons, value = kept10(res)
    assert (qv, value) == (codes.VALID_WITH_WARNING, 1250.4)
    assert codes.BASIS_EVIDENCE_MONOTONIC in reasons
    rej = res.frame[(res.frame.ts == d(10)) & (res.frame.row_status == codes.REJECTED)]
    assert rej["row_reasons"].str.contains(codes.CONFLICT_NOT_SELECTED).all()


def test_CNF_02_no_coherent_candidate_keeps_the_conflict():
    res = conflict([1300.000, 1190.000])
    c = c10(res)
    assert (c.decision, c.decision_basis, c.selected_src_row) == (codes.CONFLICT_ALL_ELIMINATED, codes.BASIS_NONE, None)
    qv, _, value = kept10(res)
    assert qv == codes.CONFLICT and np.isnan(value)
    assert "1300" in c.candidates and "1190" in c.candidates
    # one representative row keeps the slot received; the other candidate is rejected, not lost
    day = res.frame[res.frame.ts == d(10)]
    assert day["row_status"].value_counts().to_dict() == {codes.ACCEPTED: 1, codes.REJECTED: 1}
    assert day.loc[day.row_status == codes.REJECTED, "row_reasons"].str.contains(codes.CONFLICT_CANDIDATE).all()


def lp1_days(*pairs, complete=True):
    return pd.DataFrame({"meter_id": "MTR-0001", "local_date": [pd.Timestamp(f"2026-01-{n:02d}") for n, _ in pairs],
                         "kwh": [k for _, k in pairs], "complete": complete})


def test_CNF_03_both_coherent_interval_energy_decides():
    res = conflict([1249.000, 1251.900], lp1=lp1_days((9, 0.900)))
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_LP1)
    assert kept10(res)[0::2] == (codes.VALID_WITH_WARNING, 1249.0)


def test_CNF_04_interval_energy_without_separation_does_not_decide():
    res = conflict([1249.000, 1251.900], lp1=lp1_days((9, 1.500)))
    assert c10(res).decision == codes.CONFLICT_UNRESOLVED
    assert kept10(res)[0] == codes.CONFLICT


def test_CNF_05_incomplete_interval_energy_is_not_used():
    res = conflict([1249.000, 1251.900], lp1=lp1_days((9, 0.900), complete=False))
    c = c10(res)
    assert c.decision == codes.CONFLICT_UNRESOLVED
    assert "LP1: not applicable" in c.tests


def test_CNF_06_tariff_sum_decides():
    anchors = dict(kwh_t1="999", kwh_t2="199", kwh_t3="48")
    recs = [dict(meter_id="MTR-0001", ts=d(9), kwh_total="1246", **anchors),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1249.000", kwh_t1="1000", kwh_t2="200", kwh_t3="49"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1251.900", kwh_t1="1000", kwh_t2="200", kwh_t3="49"),
            dict(meter_id="MTR-0001", ts=d(11), kwh_total="1252.600", kwh_t1="1001", kwh_t2="201", kwh_t3="50")]
    res = run(recs)
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_TARIFF_SUM)
    assert kept10(res)[2] == 1249.0


def test_CNF_07_heuristics_are_off_by_default():
    res = conflict([1249.000, 1251.900])
    assert (c10(res).decision, c10(res).decision_basis) == (codes.CONFLICT_UNRESOLVED, codes.BASIS_NONE)


def test_CNF_08_interpolation_picks_a_received_candidate_and_stays_suspect():
    res = conflict([1249.000, 1251.900], cfg=RegisterConfig(heuristic_tiebreak=True))
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_HEURISTIC_INTERPOLATION)
    qv, _, value = kept10(res)
    assert qv == codes.SUSPECT
    assert value == 1249.0                       # a received reading, never the target 1250.35
    assert "1250.35" in c.tests and "not a reading" in c.tests


def test_CNF_09_median_heuristic_with_one_anchor():
    res = conflict([1250.400, 1249.000], before=((7, 1244.1), (8, 1246.1), (9, 1248.1)), after=(),
                   cfg=RegisterConfig(heuristic_tiebreak=True))
    c = c10(res)
    assert c.decision_basis == codes.BASIS_HEURISTIC_MEDIAN
    assert kept10(res)[0::2] == (codes.SUSPECT, 1250.4)


def test_CNF_10_one_anchor_eliminates_one_candidate():
    res = conflict([1250.400, 1247.000], after=())
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC_ONESIDED)


def test_CNF_11_no_neighbours():
    res = conflict([1250.4, 1251.0], before=(), after=())
    assert c10(res).decision == codes.CONFLICT_NO_CONTEXT
    assert kept10(res)[0] == codes.CONFLICT


def test_CNF_12_missing_day_between_anchor_and_conflict():
    res = conflict([1249.500, 1255.000], before=((8, 1246.300),))
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC)
    assert kept10(res)[2] == 1249.5
    assert "2026-01-08@1246.3" in c.anchors


def test_CNF_13_anchor_beyond_the_gap_window_is_ignored():
    res = conflict([1250.400, 1253.000], before=((1, 1240.0),))   # 9 days > 7
    c = c10(res)
    assert (c.decision, c.decision_basis) == (codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC_ONESIDED)
    assert "prev=none" in c.anchors


def test_CNF_14_ambiguous_neighbour_is_not_an_anchor():
    d9 = [dict(meter_id="MTR-0001", ts=d(9), kwh_total=v) for v in ("1247.0", "1248.0")]
    res = conflict([1249.500, 1255.000], before=((8, 1246.300),), extra=d9)
    c = c10(res)
    assert "prev=2026-01-08@1246.3" in c.anchors
    assert c.decision == codes.SELECTED and kept10(res)[2] == 1249.5


def test_CNF_15_resolved_conflicts_are_never_anchors():
    d9 = [dict(meter_id="MTR-0001", ts=d(9), kwh_total=v) for v in ("1247.5", "1300.0")]
    res = conflict([1247.000, 1249.000], before=((8, 1246.300),), extra=d9)
    t = res.conflicts.set_index("local_date")
    assert t.loc[pd.Timestamp("2026-01-09"), "decision"] == codes.SELECTED            # D9 resolved
    c = t.loc[pd.Timestamp("2026-01-10")]
    assert "prev=2026-01-08" in c.anchors                                           # not the resolved D9
    assert c.decision == codes.CONFLICT_UNRESOLVED                                  # would be SELECTED if chained


def test_CNF_16_invalid_neighbour_is_skipped():
    res = conflict([1248.0, 1245.0], before=((7, 1244.0), (8, 1246.0), (9, 1900.0)))
    assert q(res, d(9))[:2] == (codes.INVALID, codes.REGISTER_SPIKE)
    c = c10(res)
    assert "prev=2026-01-08@1246" in c.anchors
    assert (c.decision, kept10(res)[2]) == (codes.SELECTED, 1248.0)


def test_CNF_17_segment_boundary_between_anchors():
    res = conflict([1249.0, 1250.0], after=((11, 0.5), (12, 2.0)))
    assert q(res, d(11))[1] == codes.REGISTER_RESET
    assert c10(res).decision == codes.CONFLICT_AT_SEGMENT_BOUNDARY


def test_CNF_18_registers_pointing_to_different_rows_are_never_mixed():
    schema = ProfileSchema(Profile.REGISTER, "%d/%m/%Y", columns={c: c for c in ("meter_id", "ts", "kwh_total", "kwh_t1")})
    recs = [dict(meter_id="MTR-0001", ts=d(9), kwh_total="1248.1", kwh_t1="1000.0"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1250.0", kwh_t1="1010.0"),   # A: t1 too high
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1260.0", kwh_t1="1001.0"),   # B: total too high
            dict(meter_id="MTR-0001", ts=d(11), kwh_total="1252.6", kwh_t1="1003.0")]
    res = run(recs, schema=schema)
    assert c10(res).decision == codes.CONFLICT_INCONSISTENT_REGISTERS
    assert kept10(res, "kwh_total")[0] == kept10(res, "kwh_t1")[0] == codes.CONFLICT


def test_CNF_19_only_the_differing_variable_is_in_conflict():
    recs = [dict(meter_id="MTR-0001", ts=d(9), kwh_total="1248.1"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1250.0", kvarh_pos="10.0"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1250.0", kvarh_pos="12.0"),
            dict(meter_id="MTR-0001", ts=d(11), kwh_total="1252.6")]
    res = run(recs)
    c = c10(res)
    assert (c.decision, c.variables_in_conflict) == (codes.CONFLICT_NO_CONTEXT, "kvarh_pos")
    assert kept10(res, "kwh_total")[0::2] == (codes.VALID, 1250.0)
    assert kept10(res, "kvarh_pos")[0] == codes.CONFLICT


def test_CNF_20_conflict_in_a_non_cumulative_profile():
    df = pd.DataFrame({"src_file": "synthetic.csv", "src_row": [1, 2], "meter_id": "MTR-0001",
                       "ts": ["05/01/2026 10:15"] * 2, "kwh_import": ["0.120", "0.135"]})
    t = init_variables(deduplicate(assign_time(df, INTERVAL, LIMA), INTERVAL).frame, INTERVAL)
    res = process_registers(t, INTERVAL, LIMA)
    f = res.frame
    assert f["row_status"].tolist() == [codes.ACCEPTED, codes.REJECTED]
    assert f.loc[0, "kwh_import_q"] == codes.CONFLICT and np.isnan(f.loc[0, "kwh_import"])
    assert f.loc[0, "kwh_import_raw"] == "0.120"           # raw text preserved
    assert res.conflicts.iloc[0].decision == codes.CONFLICT_UNRESOLVED
    assert res.segments.empty


def test_CNF_21_full_traceability():
    res = conflict([1250.400, 1205.000])
    c = c10(res)
    assert c.candidates.count("synthetic.csv:") == 2
    assert "kwh_total=1250.4" in c.candidates and "kwh_total=1205" in c.candidates
    assert "prev=2026-01-09@1248.1(seg0)" in c.anchors and "next=2026-01-11@1252.6(seg0)" in c.anchors
    assert "monotonic bounds eliminate" in c.tests
    assert c.selected_src_row == c.representative_src_row
    assert c.variables_in_conflict == "kwh_total"


@pytest.mark.parametrize("cfg_kw", [{}, {"heuristic_tiebreak": True}])
def test_a_heuristic_never_produces_a_valid_value(cfg_kw):
    res = conflict([1249.000, 1251.900], cfg=RegisterConfig(**cfg_kw))
    assert kept10(res)[0] in (codes.CONFLICT, codes.SUSPECT)


def test_jump_limit_also_bounds_conflict_candidates():
    # one anchor only (no upper monotonic bound): 1600 - 1248.1 = 351.9 > 14.52 * 24 = 348.48
    res = conflict([1250.0, 1600.0], after=(), limits=MONO_60A)
    c = c10(res)
    assert (c.decision, c.decision_basis, kept10(res)[2]) == (
        codes.SELECTED, codes.BASIS_EVIDENCE_MONOTONIC_ONESIDED, 1250.0)


def test_jump_bound_can_eliminate_every_candidate():
    # next anchor 1700 is valid over 48 h, but each candidate needs > 348.48 kWh in one of its two days
    res = conflict([1250.0, 1600.0], after=((11, 1700.0),), limits=MONO_60A)
    assert c10(res).decision == codes.CONFLICT_ALL_ELIMINATED


def test_no_row_is_lost_by_conflict_resolution():
    res = conflict([1250.400, 1205.000, 1251.0], extra=[dict(meter_id="MTR-0001", ts=d(12), kwh_total="1253")])
    f = res.frame
    assert len(f) == 6                                    # D9 + 3 candidates on D10 + D11 + D12
    assert (f.row_status == codes.ACCEPTED).sum() + (f.row_status == codes.REJECTED).sum() == 6
    assert (f.row_status == codes.ACCEPTED).sum() == 4    # one row per day
    assert f.loc[f.row_status == codes.REJECTED, "dup_ref"].notna().all()


def test_segment_start_between_previous_anchor_and_conflict_is_a_boundary():
    # D9 is a persistent rollback (SUSPECT, not an anchor) that opens a segment after the D8 anchor
    res = conflict([902.0, 903.0], before=((7, 1250.0), (8, 1252.0), (9, 900.0)), after=((11, 905.0),))
    assert q(res, d(9))[:2] == (codes.SUSPECT, codes.REGISTER_ROLLBACK)
    assert c10(res).decision == codes.CONFLICT_AT_SEGMENT_BOUNDARY


def test_candidate_with_a_null_register_is_not_eliminated_by_it():
    res = conflict([{"kwh_total": "1250.4"}, {"kwh_total": None}])
    c = c10(res)
    assert c.decision == codes.CONFLICT_UNRESOLVED
    assert "kwh_total=null" in c.candidates


def test_conflict_only_in_a_tariff_register_skips_interval_evidence():
    recs = [dict(meter_id="MTR-0001", ts=d(9), kwh_total="1248", kwh_t1="1000"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1250", kwh_t1="1001"),
            dict(meter_id="MTR-0001", ts=d(10), kwh_total="1250", kwh_t1="1002"),
            dict(meter_id="MTR-0001", ts=d(11), kwh_total="1252", kwh_t1="1003")]
    res = run(recs, lp1=lp1_days((9, 2.0)))
    c = c10(res)
    assert (c.variables_in_conflict, c.decision) == ("kwh_t1", codes.CONFLICT_UNRESOLVED)
    assert "LP1" not in c.tests
    assert kept10(res, "kwh_total")[0] == codes.VALID and kept10(res, "kwh_t1")[0] == codes.CONFLICT
