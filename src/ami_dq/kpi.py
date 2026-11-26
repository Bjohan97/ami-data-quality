"""Read-performance KPIs (stage 12).

New mode, per group g (meter, DCU, substation, ...) and local day d, with E(d) = expected slots of
the day for the profile (time-zone aware) and M(g, d) = roster meters of g:

    received_equiv = sum(received) / E(d)
    read_equiv     = sum(non_null) / E(d)        same criterion as the legacy KPI (count ignores nulls)
    valid_equiv    = sum(valid)    / E(d)
    read_pct       = read_equiv  / M(g, d) * 100
    valid_pct      = valid_equiv / M(g, d) * 100
    (suspect_equiv and conflict_equiv are informative)

Invariant: valid <= non_null <= received <= E(d) * M(g, d).

Legacy mode reproduces the original KPI: count of non-null values of the KPI variable per
(group, day) divided by a fixed 96 / 1 / 24, counting sub-hourly rows of the hourly profile,
keeping border days, optionally a serial-prefix filter and window, and dropping meters without
a group. ``attribute_differences`` explains every legacy-vs-new difference by a reason; the
remainder ``OTHER`` must be zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import codes
from .coverage import BORDER_CONFIRMED
from .schema import Profile

UNMAPPED = "UNMAPPED"
ALL = "ALL"
LEGACY_DIVISOR = {Profile.INTERVAL: 96, Profile.REGISTER: 1, Profile.INSTRUMENTATION: 24}

KPI_COLUMNS = ["group", "local_date", "meters", "expected_slots", "received", "non_null", "valid", "suspect",
               "conflict", "received_equiv", "read_equiv", "valid_equiv", "suspect_equiv", "conflict_equiv",
               "read_pct", "valid_pct", "day_class", "in_headline"]


def group_of(meters: pd.Series, groups: pd.DataFrame | None, group_col: str | None) -> pd.Series:
    if group_col is None:
        return pd.Series(ALL, index=meters.index)
    if groups is None or group_col not in groups.columns:
        return pd.Series(UNMAPPED, index=meters.index)
    mapping = groups.set_index("meter_id")[group_col].dropna()
    return meters.map(mapping).fillna(UNMAPPED)


def kpi_new(md: pd.DataFrame, days: pd.DataFrame | None = None, groups: pd.DataFrame | None = None,
            group_col: str | None = None) -> pd.DataFrame:
    """KPI table from ``coverage.meter_days`` output (and ``classify_days`` output for day classes)."""
    t = md.assign(group=group_of(md["meter_id"], groups, group_col))
    agg = t.groupby(["group", "local_date"]).agg(
        meters=("meter_id", "nunique"), expected_slots=("expected_slots", "first"),
        received=("received", "sum"), non_null=("non_null", "sum"), valid=("valid", "sum"),
        suspect=("suspect", "sum"), conflict=("conflict", "sum")).reset_index()
    e = agg["expected_slots"]
    for lvl in ("received", "non_null", "valid", "suspect", "conflict"):
        name = "read_equiv" if lvl == "non_null" else f"{lvl}_equiv"
        agg[name] = agg[lvl] / e
    agg["read_pct"] = agg["read_equiv"] / agg["meters"] * 100
    agg["valid_pct"] = agg["valid_equiv"] / agg["meters"] * 100
    if days is not None and len(days):
        agg = agg.merge(days[["local_date", "day_class"]], on="local_date", how="left")
    else:
        agg["day_class"] = pd.NA
    agg["in_headline"] = agg["day_class"] != BORDER_CONFIRMED
    return agg[KPI_COLUMNS].sort_values(["group", "local_date"]).reset_index(drop=True)


def headline(kpi: pd.DataFrame) -> pd.DataFrame:
    """Mean daily percentages per group over the days included in the headline."""
    inc = kpi[kpi["in_headline"]]
    out = inc.groupby("group").agg(days=("local_date", "nunique"), read_pct=("read_pct", "mean"),
                                   valid_pct=("valid_pct", "mean")).reset_index()
    excluded = kpi[~kpi["in_headline"]]
    excl = {g: ";".join(sorted(pd.to_datetime(s.unique()).strftime("%Y-%m-%d")))
            for g, s in excluded.groupby("group")["local_date"]}
    out["excluded_days"] = [excl.get(g, "") for g in out["group"]]
    return out


def _non_null(frame: pd.DataFrame, var: str) -> pd.Series:
    return ~frame[f"{var}_q"].isin([codes.NULL, codes.NOT_SUPPORTED])


def _legacy_rows(frame: pd.DataFrame, var: str, series_prefix: str, window) -> pd.DataFrame:
    rows = frame[frame["row_status"].isin([codes.ACCEPTED, codes.UNSLOTTED]) & frame["local_date"].notna()].copy()
    rows["nn"] = _non_null(rows, var)
    rows["in_prefix"] = rows["meter_id"].str.startswith(series_prefix.upper()) if series_prefix else True
    in_window = pd.Series(True, index=rows.index)
    if window is not None:
        start, end = window
        if start is not None:
            in_window &= rows["ts_local"] >= start
        if end is not None:
            in_window &= rows["ts_local"] < end
    rows["in_window"] = in_window
    return rows


def kpi_legacy(frame: pd.DataFrame, profile: Profile, var: str, groups: pd.DataFrame | None = None,
               group_col: str | None = None, series_prefix: str = "", window=None) -> pd.DataFrame:
    """Legacy KPI: count of non-null values per (group, day) / fixed divisor."""
    rows = _legacy_rows(frame, var, series_prefix, window)
    rows = rows[rows["nn"] & rows["in_prefix"] & rows["in_window"]]
    rows = rows.assign(group=group_of(rows["meter_id"], groups, group_col))
    if group_col is not None:
        rows = rows[rows["group"] != UNMAPPED]           # the original pivot dropped meters without a group
    out = rows.groupby(["group", "local_date"]).size().rename("count").reset_index()
    out["legacy_equiv"] = out["count"] / LEGACY_DIVISOR[profile]
    return out.sort_values(["group", "local_date"]).reset_index(drop=True)


DIFF_REASONS = ("SUBHOURLY_ROWS", "SERIES_FILTER", "WINDOW", "UNMAPPED", "EXPECTED_SLOTS")


def attribute_differences(frame: pd.DataFrame, profile: Profile, var: str, new: pd.DataFrame,
                          legacy: pd.DataFrame, groups: pd.DataFrame | None = None, group_col: str | None = None,
                          series_prefix: str = "", window=None) -> pd.DataFrame:
    """Explain ``legacy_equiv - read_equiv`` per (group, day). Rows contribute by exactly one reason:

    SUBHOURLY_ROWS  UNSLOTTED rows counted by legacy only            (+1 / divisor)
    SERIES_FILTER   slots of meters outside the legacy prefix       (-1 / E)
    WINDOW          slots outside the legacy window                 (-1 / E)
    UNMAPPED        slots of meters without a group (new mode only) (-1 / E)
    EXPECTED_SLOTS  fixed legacy divisor instead of E(d)            (1/divisor - 1/E)
    OTHER           remainder computed from the two KPI tables; must be 0.
    BORDER_CONFIRMED rows are reported separately (contribution 0: excluded from the new headline).
    """
    div = LEGACY_DIVISOR[profile]
    rows = _legacy_rows(frame, var, series_prefix, window)
    rows = rows[rows["nn"]].assign(group=group_of(rows["meter_id"], groups, group_col))
    e_day = new.groupby("local_date")["expected_slots"].first()
    rows["E"] = rows["local_date"].map(e_day)
    mapped = rows["group"] != UNMAPPED if group_col is not None else pd.Series(True, index=rows.index)
    acc = rows["row_status"] == codes.ACCEPTED
    reason = pd.Series(pd.NA, index=rows.index, dtype=object)
    contrib = pd.Series(0.0, index=rows.index)
    m = ~acc & rows["in_prefix"] & rows["in_window"] & mapped
    reason[m], contrib[m] = "SUBHOURLY_ROWS", 1 / div
    m = acc & ~rows["in_prefix"]
    reason[m], contrib[m] = "SERIES_FILTER", -1 / rows.loc[m, "E"]
    m = acc & rows["in_prefix"] & ~rows["in_window"]
    reason[m], contrib[m] = "WINDOW", -1 / rows.loc[m, "E"]
    m = acc & rows["in_prefix"] & rows["in_window"] & ~mapped
    reason[m], contrib[m] = "UNMAPPED", -1 / rows.loc[m, "E"]
    m = acc & rows["in_prefix"] & rows["in_window"] & mapped
    reason[m], contrib[m] = "EXPECTED_SLOTS", 1 / div - 1 / rows.loc[m, "E"]
    parts = (pd.DataFrame({"group": rows["group"], "local_date": rows["local_date"], "reason": reason,
                           "contribution": contrib})
             .dropna(subset=["reason"]).groupby(["group", "local_date", "reason"])["contribution"].sum()
             .reset_index())
    parts = parts[parts["contribution"].abs() > 1e-12]

    both = new[["group", "local_date", "read_equiv", "day_class"]].merge(
        legacy[["group", "local_date", "legacy_equiv"]], on=["group", "local_date"], how="outer").fillna(
        {"read_equiv": 0.0, "legacy_equiv": 0.0})
    both["difference"] = both["legacy_equiv"] - both["read_equiv"]
    explained = parts.groupby(["group", "local_date"])["contribution"].sum().rename("explained")
    both = both.merge(explained.reset_index(), on=["group", "local_date"], how="left").fillna({"explained": 0.0})
    other = both.assign(reason="OTHER", contribution=both["difference"] - both["explained"])
    other.loc[other["contribution"].abs() < 1e-9, "contribution"] = 0.0
    border = both[both["day_class"] == BORDER_CONFIRMED].assign(reason=BORDER_CONFIRMED, contribution=0.0)
    out = pd.concat([parts, other[["group", "local_date", "reason", "contribution"]],
                     border[["group", "local_date", "reason", "contribution"]]], ignore_index=True)
    return out.sort_values(["group", "local_date", "reason"]).reset_index(drop=True)


def check_invariants(kpi: pd.DataFrame) -> None:
    """valid <= non_null <= received <= E * M for every row (raises AssertionError)."""
    bad = ~((kpi["valid"] <= kpi["non_null"]) & (kpi["non_null"] <= kpi["received"])
            & (kpi["received"] <= kpi["expected_slots"] * kpi["meters"]))
    if bad.any():
        raise AssertionError(f"KPI invariant violated in {int(bad.sum())} rows")
