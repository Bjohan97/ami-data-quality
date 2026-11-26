"""Slots, meter-day coverage and day classification (stages 10-11).

Three levels per slot (meter, profile, interval start on the local grid):

``received``  an ACCEPTED row is mapped to the slot (UNSLOTTED rows do not count)
``non_null``  received and the KPI variable has a value (INVALID, SUSPECT and CONFLICT included)
``valid``     non_null and the KPI variable quality is VALID or VALID_WITH_WARNING

After de-duplication and conflict handling there is at most one ACCEPTED row per slot, so a
slot counts at most once: duplicates can never inflate coverage.

Day classes (per profile and local date)
----------------------------------------
BORDER_CONFIRMED    first/last day of the extract with evidence of truncation: an extraction
                    manifest window that cuts the day, or the structural pattern "every meter
                    stops (starts) at the same slot, data are dense up to it and the neighbouring
                    day is normal". Only this class is excluded from headline KPIs.
BORDER_SUSPECTED    first/last day with low coverage but without that evidence. Kept.
FLEET_LOW_COVERAGE  any other day with low median coverage. Kept (a real outage must stay visible);
                    ``SIMULTANEOUS_STOP`` is noted when the whole fleet stops at the same slot.
NORMAL              everything else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import codes
from .config import CoverageSettings
from .timegrid import expected_slots
from .variables import USABLE

BORDER_CONFIRMED = "BORDER_CONFIRMED"
BORDER_SUSPECTED = "BORDER_SUSPECTED"
FLEET_LOW_COVERAGE = "FLEET_LOW_COVERAGE"
NORMAL = "NORMAL"
SIMULTANEOUS_STOP = "SIMULTANEOUS_STOP"
COMPLETE, PARTIAL, MISSING = "COMPLETE", "PARTIAL", "MISSING"

MEMBER_DAY_COLUMNS = ["meter_id", "local_date", "expected_slots", "received", "non_null", "valid", "suspect",
                      "conflict", "received_cov", "state", "longest_gap"]


@dataclass(frozen=True)
class Manifest:
    """Window requested from the source system (local wall time; start inclusive, end exclusive)."""

    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None


def slot_flags(frame: pd.DataFrame, kpi_variable: str) -> pd.DataFrame:
    """One row per received slot with the three levels (0/1) plus SUSPECT / CONFLICT flags."""
    acc = frame[(frame["row_status"] == codes.ACCEPTED) & frame["slot_index"].notna()]
    q = acc[f"{kpi_variable}_q"]
    out = pd.DataFrame({
        "meter_id": acc["meter_id"],
        "local_date": acc["local_date"],
        "slot_index": acc["slot_index"].astype("int64"),
        "received": 1,
        "non_null": (~q.isin([codes.NULL, codes.NOT_SUPPORTED])).astype(int),
        "valid": q.isin(USABLE).astype(int),
        "suspect": (q == codes.SUSPECT).astype(int),
        "conflict": (q == codes.CONFLICT).astype(int),
    })
    if out.duplicated(["meter_id", "local_date", "slot_index"]).any():   # pragma: no cover - invariant
        raise AssertionError("more than one ACCEPTED row per slot")
    return out.reset_index(drop=True)


def _longest_gap(slots: pd.DataFrame) -> pd.Series:
    """Longest run of missing slots per (meter, day), using the expected slot count."""
    s = slots.sort_values(["meter_id", "local_date", "slot_index"])
    g = s.groupby(["meter_id", "local_date"], sort=False)
    inner = (g["slot_index"].diff() - 1).fillna(0)
    lead = g["slot_index"].transform("min")
    trail = s["expected_slots"] - 1 - g["slot_index"].transform("max")
    per_row = pd.concat([inner, lead, trail], axis=1).max(axis=1)
    return per_row.groupby([s["meter_id"], s["local_date"]]).max().astype(int)


def meter_days(frame: pd.DataFrame, kpi_variable: str, tz: str, step_minutes: int | None,
               roster: list[str] | None = None, days: list | None = None) -> pd.DataFrame:
    """Coverage of every (roster meter, day). Missing meter-days are added with zeros.

    ``roster``: meters expected (default: meters with at least one ACCEPTED row).
    ``days``: dates to evaluate (default: every date from the first to the last observed).
    """
    slots = slot_flags(frame, kpi_variable)
    if roster is None:
        roster = sorted(frame.loc[frame["row_status"] == codes.ACCEPTED, "meter_id"].dropna().unique())
    if days is None:
        obs = frame.loc[frame["row_status"] == codes.ACCEPTED, "local_date"].dropna()
        days = list(pd.date_range(obs.min(), obs.max(), freq="D")) if len(obs) else []
    days = pd.to_datetime(pd.Series(days, dtype="datetime64[ns]"))
    exp = pd.Series(expected_slots(days, tz, step_minutes).to_numpy(), index=days.to_numpy())
    grid = pd.MultiIndex.from_product([roster, days], names=["meter_id", "local_date"])
    agg = slots.groupby(["meter_id", "local_date"])[["received", "non_null", "valid", "suspect", "conflict"]].sum()
    md = agg.reindex(grid, fill_value=0).reset_index()
    md["expected_slots"] = md["local_date"].map(exp).astype(int)
    md["received_cov"] = md["received"] / md["expected_slots"]
    md["state"] = np.where(md["received"] == 0, MISSING,
                           np.where(md["received"] >= md["expected_slots"], COMPLETE, PARTIAL))
    if len(slots):
        slots = slots.assign(expected_slots=slots["local_date"].map(exp))
        gap = _longest_gap(slots.dropna(subset=["expected_slots"])).rename("longest_gap").reset_index()
        md = md.merge(gap, on=["meter_id", "local_date"], how="left")
    else:
        md["longest_gap"] = np.nan
    md["longest_gap"] = md["longest_gap"].fillna(md["expected_slots"]).astype(int)
    return md[MEMBER_DAY_COLUMNS]


def classify_days(md: pd.DataFrame, frame: pd.DataFrame, cfg: CoverageSettings,
                  manifest: Manifest | None = None) -> pd.DataFrame:
    """One row per day with the metrics and the class (see module docstring)."""
    slots = frame[(frame["row_status"] == codes.ACCEPTED) & frame["slot_index"].notna()][
        ["meter_id", "local_date", "slot_index"]].astype({"slot_index": "int64"})
    days = sorted(md["local_date"].unique())
    first_day, last_day = (days[0], days[-1]) if days else (None, None)
    med = md.groupby("local_date")["received_cov"].median()
    exp = md.groupby("local_date")["expected_slots"].first()
    rows = []
    for d in days:
        s = slots[slots["local_date"] == d]
        e = int(exp[d])
        if len(s):
            per_m = s.groupby("meter_id")["slot_index"].agg(["min", "max", "size"])
            s_first, s_last = int(per_m["min"].min()), int(per_m["max"].max())
            share_last = float((per_m["max"] == s_last).mean())
            share_first = float((per_m["min"] == s_first).mean())
            density = float((per_m["size"] / (s_last - s_first + 1)).median())
        else:
            s_first = s_last = None
            share_last = share_first = density = 0.0
        rows.append({"local_date": d, "expected_slots": e, "fleet_median_cov": float(med[d]),
                     "s_first": s_first, "s_last": s_last, "share_first": share_first,
                     "share_last": share_last, "density": density})
    t = pd.DataFrame(rows)
    if t.empty:
        return t.assign(neighbour_cov=[], day_class=[], evidence=[], note=[])
    t["neighbour_cov"] = np.nan
    classes, evidence, notes = [], [], []
    for i, r in t.iterrows():
        d, cls, ev, note = r.local_date, NORMAL, "NONE", ""
        is_last, is_first = d == last_day, d == first_day
        day_end = d + pd.Timedelta(days=1)
        if is_last and len(t) > 1:
            t.at[i, "neighbour_cov"] = t.at[i - 1, "fleet_median_cov"]
        elif is_first and len(t) > 1:
            t.at[i, "neighbour_cov"] = t.at[i + 1, "fleet_median_cov"]
        neighbour = t.at[i, "neighbour_cov"]
        manifest_cut = manifest is not None and (
            (is_last and manifest.end is not None and d < manifest.end < day_end)
            or (is_first and manifest.start is not None and d < manifest.start < day_end))
        structural = False
        if r.s_last is not None and pd.notna(neighbour) and neighbour >= cfg.border_prev_day_cov_min \
                and r.density >= cfg.border_density_min:
            if is_last and r.s_last < r.expected_slots - 1 and r.share_last >= cfg.border_share_last_min:
                structural = True
            if is_first and r.s_first > 0 and r.share_first >= cfg.border_share_last_min:
                structural = True
        if (is_first or is_last) and (manifest_cut or structural):
            cls, ev = BORDER_CONFIRMED, "MANIFEST" if manifest_cut else "STRUCTURAL"
        elif (is_first or is_last) and r.fleet_median_cov < cfg.border_suspected_cov_max:
            cls = BORDER_SUSPECTED
        elif r.fleet_median_cov < cfg.fleet_low_coverage_max:
            cls = FLEET_LOW_COVERAGE
            if r.s_last is not None and r.s_last < r.expected_slots - 1 and r.share_last >= cfg.border_share_last_min:
                note = SIMULTANEOUS_STOP
        classes.append(cls)
        evidence.append(ev)
        notes.append(note)
    t["day_class"], t["evidence"], t["note"] = classes, evidence, notes
    return t
