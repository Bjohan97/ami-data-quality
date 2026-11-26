"""Duplicates and supply resolution (matrix section B: DUP-*, META-*; TZ-07). Synthetic data."""

from dataclasses import replace

import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.dedup import canonical_supply, deduplicate, rejected_rows, resolve_supply
from ami_dq.rules.row import filter_series_prefix
from ami_dq.timegrid import assign_time

from conftest import INSTRUMENTATION, INTERVAL, REGISTER

LIMA, MADRID = "America/Lima", "Europe/Madrid"

INTERVAL_S = replace(INTERVAL, columns={**INTERVAL.columns, "supply_id": "sp", "status": "st"})
REGISTER_S = replace(REGISTER, columns={**REGISTER.columns, "supply_id": "sp", "status": "st"})
INSTR_S = replace(INSTRUMENTATION, columns={**INSTRUMENTATION.columns, "supply_id": "sp"})


def frame(records, schema, tz=LIMA, src="synthetic.csv"):
    """records: list of dicts with canonical keys; provenance added in order."""
    df = pd.DataFrame(records)
    df.insert(0, "src_row", range(1, len(df) + 1))
    df.insert(0, "src_file", src)
    return assign_time(df, schema, tz)


def run(records, schema=INTERVAL_S, **kw):
    return deduplicate(frame(records, schema, **kw), schema)


R = dict(meter_id="MTR-0001", ts="05/01/2026 10:15", kwh_import="0.120", supply_id_raw="S-11111", status="0")


# --- DUP: exact duplicates -------------------------------------------------------

def test_DUP_01_exact_duplicate_keeps_lowest_src_row():
    res = run([R, R])
    f = res.frame
    assert f["row_status"].tolist() == [codes.ACCEPTED, codes.REJECTED]
    assert f.loc[1, "row_reasons"] == codes.DUP_EXACT
    assert f.loc[1, "dup_ref"] == "synthetic.csv:1"
    assert pd.isna(f.loc[1, "slot_index"])
    assert f.loc[0, "slot_index"] == 41
    d = res.duplicates.iloc[0]
    assert (d.dup_type, d.n_rows, d.kept_src_rows) == (codes.DUP_TYPE_EXACT, 2, "synthetic.csv:1")


def test_DUP_02_three_identical_daily_rows():
    r = dict(meter_id="MTR-0001", ts="21/12/2025", kwh_total="1250.400", supply_id_raw="S-1", status="1")
    res = run([r, r, r], schema=REGISTER_S)
    assert res.frame["row_status"].value_counts().to_dict() == {codes.REJECTED: 2, codes.ACCEPTED: 1}
    assert res.frame.loc[res.frame.row_status == codes.REJECTED, "dup_ref"].unique().tolist() == ["synthetic.csv:1"]


def test_DUP_03_meter_id_whitespace_is_normalised_before_comparison():
    from ami_dq.schema import apply_schema

    raw = pd.DataFrame({"src_file": ["f.csv"] * 2, "src_row": [1, 2],
                        "meter_serial": ["MTR-0001 ", "MTR-0001"], "interval_start": ["05/01/2026 10:15"] * 2,
                        "active_import_kwh": ["0.120"] * 2})
    df = assign_time(apply_schema(raw, INTERVAL), INTERVAL, LIMA)
    res = deduplicate(df, INTERVAL)
    assert res.frame["row_reasons"].tolist() == ["", codes.DUP_EXACT]


def test_DUP_04_exact_copy_in_another_file_is_a_duplicate():
    a = frame([R], INTERVAL_S, src="a.csv")
    b = frame([R], INTERVAL_S, src="b.csv")
    res = deduplicate(pd.concat([b, a], ignore_index=True), INTERVAL_S)
    # deterministic: the copy from a.csv (lowest (src_file, src_row)) is kept
    kept = res.frame[res.frame.row_status == codes.ACCEPTED]
    assert kept["src_file"].tolist() == ["a.csv"]


def test_no_duplicates_returns_empty_table():
    res = run([R, {**R, "ts": "05/01/2026 10:30"}])
    assert res.duplicates.empty
    assert res.frame["row_status"].eq(codes.ACCEPTED).all()


# --- META: metadata-only duplicates and supply resolution ------------------------

def test_META_01_same_energy_different_supply_resolved_cross_profile():
    lp2 = frame([
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="1250.400", supply_id_raw="S-11111", status="1"),
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="1250.400", supply_id_raw="S-0000099999", status="1"),
    ], REGISTER_S)
    res = deduplicate(lp2, REGISTER_S)
    f = res.frame
    assert f["row_status"].tolist() == [codes.ACCEPTED, codes.REJECTED]
    assert f.loc[0, "row_reasons"] == codes.DUP_METADATA_CONFLICT
    assert f.loc[1, "row_reasons"] == codes.DUP_METADATA
    d = res.duplicates.iloc[0]
    assert d.dup_type == codes.DUP_TYPE_METADATA
    assert d.differing_columns == "supply_id_raw"
    assert d.supply_ids_observed == "S-0000099999;S-11111"

    lp1 = frame([{**R, "ts": "10/01/2026 00:00"}], INTERVAL_S)
    table, frames = resolve_supply({"interval_profile": deduplicate(lp1, INTERVAL_S).frame,
                                    "register_profile": f})
    row = table.set_index("meter_id").loc["MTR-0001"]
    assert row.supply_id_selected == "S-11111"
    assert row.selection_method == codes.METHOD_CROSS_PROFILE
    assert row.flag == codes.SUPPLY_RESOLVED
    assert "S-99999" in row.reason                        # alternative named in the reason
    assert "S-0000099999" in row.supply_ids_observed       # raw form kept
    # raw ids are untouched in the data; the selection is a separate column
    reg = frames["register_profile"]
    assert reg["supply_id_raw"].tolist() == ["S-11111", "S-0000099999"]
    assert reg["supply_id_selected"].unique().tolist() == ["S-11111"]
    # the rejected duplicate keeps its full original content
    rej = rejected_rows(reg)
    assert rej.iloc[0]["supply_id_raw"] == "S-0000099999" and rej.iloc[0]["kwh_total"] == "1250.400"


def test_META_02_ambiguous_without_other_profiles():
    lp2 = frame([
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="1250.400", supply_id_raw="S-11111", status="1"),
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="1250.400", supply_id_raw="S-0000099999", status="1"),
    ], REGISTER_S)
    table, frames = resolve_supply({"register_profile": deduplicate(lp2, REGISTER_S).frame})
    row = table.iloc[0]
    assert row.flag == codes.SUPPLY_AMBIGUOUS
    assert row.selection_method == codes.METHOD_NONE
    assert pd.isna(row.supply_id_selected)
    assert frames["register_profile"]["supply_id_selected"].isna().all()
    assert row.n_candidates == 2


def test_META_03_majority_is_only_a_suggestion():
    recs = [dict(meter_id="MTR-0001", ts=f"{d:02d}/01/2026", kwh_total=str(1000 + d), supply_id_raw="S-A")
            for d in range(1, 31)]
    recs += [dict(meter_id="MTR-0001", ts=f"{d:02d}/01/2026", kwh_total=str(1000 + d), supply_id_raw="S-B")
             for d in (30, 31)]
    recs[-1]["kwh_total"] = "1031"
    table, _ = resolve_supply({"register_profile": deduplicate(frame(recs, REGISTER_S), REGISTER_S).frame})
    row = table.iloc[0]
    assert row.flag == codes.SUPPLY_AMBIGUOUS
    assert pd.isna(row.supply_id_selected)
    assert row.suggested_supply_id == "S-A"
    assert "not evidence" in row.reason


def test_META_04_leading_zeros_are_the_same_supply():
    assert canonical_supply("S-0012345") == canonical_supply("S-12345") == "S-12345"
    assert canonical_supply("0000012345") == "12345"
    assert canonical_supply("000") == "0"
    assert canonical_supply("  abc ") == "ABC"
    assert canonical_supply(None) is None and canonical_supply("  ") is None and canonical_supply(float("nan")) is None
    df = frame([
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="1", supply_id_raw="S-0012345"),
        dict(meter_id="MTR-0001", ts="11/01/2026", kwh_total="2", supply_id_raw="S-12345"),
    ], REGISTER_S)
    table, _ = resolve_supply({"register_profile": df})
    assert table.iloc[0].flag == codes.SUPPLY_UNIQUE
    # reported as written in the export (tie between the two raw forms -> first in sorted order)
    assert table.iloc[0].supply_id_selected == "S-0012345"


def test_selected_supply_keeps_the_most_frequent_raw_form():
    df = frame([dict(meter_id="MTR-0001", ts=f"{d:02d}/01/2026", kwh_total=str(d), supply_id_raw=raw)
                for d, raw in ((1, "S-0007"), (2, "S-0007"), (3, "S-7"))], REGISTER_S)
    table, frames = resolve_supply({"register_profile": df})
    assert table.iloc[0].supply_id_selected == "S-0007"
    assert frames["register_profile"]["supply_id_selected"].unique().tolist() == ["S-0007"]


def test_META_05_status_only_difference():
    res = run([R, {**R, "status": "4"}])
    assert res.frame["row_status"].tolist() == [codes.ACCEPTED, codes.REJECTED]
    d = res.duplicates.iloc[0]
    assert (d.dup_type, d.statuses_observed, d.differing_columns) == (codes.DUP_TYPE_METADATA, "0;4", "status")


def test_META_05b_number_format_only_difference_is_not_a_value_conflict():
    res = run([R, {**R, "kwh_import": "0.12"}])
    assert res.duplicates.iloc[0].dup_type == codes.DUP_TYPE_METADATA
    assert res.duplicates.iloc[0].differing_columns == "kwh_import"


def test_META_06_nothing_is_lost():
    recs = [R, R, {**R, "status": "4"}, {**R, "kwh_import": "0.135"}, {**R, "ts": "05/01/2026 10:30"},
            {**R, "ts": "05/01/2026 10:07"}]
    res = run(recs)
    f = res.frame
    assert len(f) == len(recs)
    kept = (f.row_status == codes.ACCEPTED).sum()
    assert kept + len(rejected_rows(f)) == len(recs)


def test_master_data_resolution_and_mismatch():
    lp2 = frame([
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="5", supply_id_raw="S-1"),
        dict(meter_id="MTR-0001", ts="10/01/2026", kwh_total="5", supply_id_raw="S-2"),
        dict(meter_id="MTR-0002", ts="10/01/2026", kwh_total="6", supply_id_raw="S-3"),
        dict(meter_id="MTR-0002", ts="10/01/2026", kwh_total="6", supply_id_raw="S-4"),
    ], REGISTER_S)
    table, _ = resolve_supply({"register_profile": deduplicate(lp2, REGISTER_S).frame},
                              master={"MTR-0001": "S-0002", "MTR-0002": "S-9"})
    t = table.set_index("meter_id")
    assert (t.loc["MTR-0001", "selection_method"], t.loc["MTR-0001", "supply_id_selected"]) == (codes.METHOD_MASTER_DATA, "S-2")
    assert t.loc["MTR-0002", "flag"] == codes.SUPPLY_AMBIGUOUS
    assert "master-data identifier not observed" in t.loc["MTR-0002", "reason"]


def test_cross_profile_disagreement_and_no_shared_date():
    lp1 = frame([{**R, "ts": "10/01/2026 00:00", "supply_id_raw": "S-A"},
                 {**R, "meter_id": "MTR-0002", "ts": "01/01/2026 00:00", "supply_id_raw": "S-C"}], INTERVAL_S)
    lp3 = frame([dict(meter_id="MTR-0001", ts="10/01/2026 00:00", current_l1="1", supply_id_raw="S-B")], INSTR_S)
    lp2 = frame([
        dict(meter_id="MTR-0002", ts="20/01/2026", kwh_total="5", supply_id_raw="S-C"),
        dict(meter_id="MTR-0002", ts="20/01/2026", kwh_total="5", supply_id_raw="S-D"),
    ], REGISTER_S)
    table, _ = resolve_supply({"interval_profile": lp1, "instrumentation_profile": lp3,
                               "register_profile": deduplicate(lp2, REGISTER_S).frame})
    t = table.set_index("meter_id")
    assert "disagree" in t.loc["MTR-0001", "reason"]
    assert "no shared date" in t.loc["MTR-0002", "reason"]
    assert (t["flag"] == codes.SUPPLY_AMBIGUOUS).all()


def test_disjoint_periods_are_reported_as_possible_supply_change():
    recs = [dict(meter_id="MTR-0001", ts=f"{d:02d}/01/2026", kwh_total=str(d), supply_id_raw="S-OLD") for d in (1, 2)]
    recs += [dict(meter_id="MTR-0001", ts=f"{d:02d}/01/2026", kwh_total=str(d), supply_id_raw="S-NEW") for d in (3, 4)]
    recs.append(dict(meter_id="MTR-0001", ts="04/01/2026", kwh_total="4", supply_id_raw="S-OLD"))
    recs[-1]["ts"] = "02/01/2026"; recs[-1]["kwh_total"] = "2"; recs[-1]["supply_id_raw"] = "S-OLD"
    table, _ = resolve_supply({"register_profile": deduplicate(frame(recs, REGISTER_S), REGISTER_S).frame})
    assert "possible supply change" in table.iloc[0].reason


def test_no_supply_column_gives_empty_table():
    df = frame([dict(meter_id="MTR-0001", ts="05/01/2026 10:15", kwh_import="1")], INTERVAL)
    table, frames = resolve_supply({"interval_profile": df})
    assert table.empty and "supply_id_selected" in frames["interval_profile"]


# --- VALUE conflicts are flagged, not resolved, in this stage --------------------

def test_value_conflict_keeps_both_rows_accepted():
    res = run([R, {**R, "kwh_import": "0.135"}, R])
    f = res.frame
    assert f["row_status"].tolist() == [codes.ACCEPTED, codes.ACCEPTED, codes.REJECTED]
    assert f.loc[0, "row_reasons"] == f.loc[1, "row_reasons"] == codes.DUP_VALUE_CONFLICT
    assert f.loc[2, "row_reasons"] == codes.DUP_EXACT
    d = res.duplicates.iloc[0]
    assert (d.dup_type, d.kept_src_rows, d.differing_columns) == (
        codes.DUP_TYPE_VALUE, "synthetic.csv:1;synthetic.csv:2", "kwh_import")


def test_rejected_by_time_rules_are_not_duplicates():
    res = run([{**R, "ts": "05/01/2026 10:07"}, {**R, "ts": "05/01/2026 10:07"}])
    assert res.duplicates.empty
    assert res.frame["row_reasons"].eq(codes.OFF_GRID).all()


def test_shuffled_input_gives_the_same_decisions():
    recs = [R, {**R, "status": "4"}, {**R, "kwh_import": "0.135"}, R, {**R, "ts": "05/01/2026 10:30"}]
    a = run(recs).frame.sort_values("src_row")
    shuffled = frame(recs, INTERVAL_S).sample(frac=1, random_state=7)
    b = deduplicate(shuffled, INTERVAL_S).frame.sort_values("src_row")
    cols = ["src_row", "row_status", "row_reasons", "dup_ref", "dup_type"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


# --- TZ-07 completed: third identical row in the repeated hour --------------------

def test_TZ_07_third_identical_row_is_an_exact_duplicate():
    recs = [dict(meter_id="MTR-0001", ts="25/10/2026 02:15", kwh_import=v) for v in ("0.10", "0.11", "0.10")]
    df = pd.DataFrame(recs)
    df.insert(0, "src_row", [1, 2, 3]); df.insert(0, "src_file", "synthetic.csv")
    res = deduplicate(assign_time(df, INTERVAL, MADRID), INTERVAL)
    assert res.frame["row_status"].tolist() == [codes.ACCEPTED, codes.ACCEPTED, codes.REJECTED]
    assert res.frame.loc[2, "row_reasons"] == f"{codes.AMBIGUOUS_LOCAL_TIME}|{codes.DUP_EXACT}"
    assert res.frame.loc[2, "dup_ref"] == "synthetic.csv:1"


# --- legacy series filter -----------------------------------------------------------

@pytest.mark.parametrize("prefix, expected", [("", [codes.ACCEPTED] * 2), ("MTR", [codes.ACCEPTED, codes.REJECTED])])
def test_series_prefix_filter(prefix, expected):
    df = frame([R, {**R, "meter_id": "XYZ-1"}], INTERVAL_S)
    out = filter_series_prefix(df, prefix)
    assert out["row_status"].tolist() == expected
    if prefix:
        assert out.loc[1, "row_reasons"] == codes.SERIES_FILTERED


def test_DUP_23_vectorised_detection_matches_a_naive_loop():
    """Correctness half of DUP-23 (timing is measured by tools/benchmark_synthetic.py)."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 10_000
    meters = [f"MTR-{i:04d}" for i in range(50)]
    recs = [dict(meter_id=meters[i % 50], ts=f"{1 + (i // 50) // 96:02d}/01/2026 "
                 f"{((i // 50) % 96) // 4:02d}:{((i // 50) % 4) * 15:02d}", kwh_import=f"{rng.uniform(0, 1):.3f}")
            for i in range(n)]
    dup_idx = rng.choice(n, size=10, replace=False)                      # 0.1 % exact duplicates
    recs += [dict(recs[i]) for i in dup_idx]
    res = deduplicate(frame(recs, INTERVAL), INTERVAL)
    flagged = set(res.frame.index[res.frame.row_reasons == codes.DUP_EXACT])
    seen, naive = {}, set()                                               # first occurrence wins
    for i, r in enumerate(recs):
        key = (r["meter_id"], r["ts"], r["kwh_import"])
        if key in seen:
            naive.add(i)
        else:
            seen[key] = i
    assert flagged == naive and len(flagged) == 10
