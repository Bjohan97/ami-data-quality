"""Timestamps, time zones and the slot grid of each profile.

Conventions (see the functional design, stage 3):

* Export timestamps are **local wall-clock time** with no offset. They are parsed with an
  explicit format; nothing is inferred (no ``dayfirst`` guessing, no mixed formats).
* Interval and instrumentation profiles: a timestamp marks the **beginning** of its interval;
  the interval belongs to the local calendar date of that beginning.
* Register profile: one reading per local date (read at 00:00 of the date).
* Timestamps are never converted to UTC here. UTC is only used internally to measure elapsed
  time across daylight-saving transitions.
* Expected slots per day are computed from the real length of the local day, so a 15-minute
  profile has 96 slots normally and 92 / 100 on spring-forward / fall-back days.

Daylight-saving rules:

* a non-existent local time (spring-forward gap) -> row REJECTED, NONEXISTENT_LOCAL_TIME;
* an ambiguous local time (fall-back overlap) without an offset column: the 1st occurrence per
  (meter, timestamp) is taken as daylight time (fold 0) and the 2nd as standard time (fold 1),
  both flagged AMBIGUOUS_LOCAL_TIME. A 3rd or later occurrence takes the fold of an earlier
  occurrence with identical content (so de-duplication sees it as an exact duplicate), or
  fold 1 otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from . import codes
from .schema import ConfigError, Profile, ProfileSchema

MINUTES_PER_DAY = 24 * 60


@dataclass(frozen=True)
class Window:
    """Analysis window in local wall-clock time: ``start`` inclusive, ``end`` exclusive."""

    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None


def check_timezone(tz: str) -> str:
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        raise ConfigError("CONFIG_INVALID", f"unknown time zone {tz!r}") from None
    return tz


def parse_local(values: pd.Series, date_format: str) -> pd.Series:
    """Strictly parse text timestamps. Unparseable values become NaT.

    Day and month are accepted with or without a leading zero (``4/01/2026`` == ``04/01/2026``),
    but the field order is fixed by ``date_format``.
    """
    return pd.to_datetime(values, format=date_format, errors="coerce")


def _local_midnight(dates: pd.Series, tz: str) -> pd.Series:
    """Aware timestamp of the first existing instant of each local date."""
    naive = pd.to_datetime(dates)
    return naive.dt.tz_localize(tz, ambiguous=np.zeros(len(naive), dtype=bool), nonexistent="shift_forward")


def expected_slots(dates, tz: str, step_minutes: int | None) -> pd.Series:
    """Number of grid slots of each local date.

    ``step_minutes=None`` (register profile) always gives 1.
    """
    dates = pd.Series(pd.to_datetime(pd.Series(dates)).dt.normalize())
    if step_minutes is None:
        return pd.Series(np.ones(len(dates), dtype=int), index=dates.index)
    start = _local_midnight(dates, tz)
    end = _local_midnight(dates + pd.Timedelta(days=1), tz)
    minutes = (end - start).dt.total_seconds() / 60
    return (minutes // step_minutes).astype(int)


def _content_key(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in df.columns if c not in ("src_file", "src_row")]
    return pd.util.hash_pandas_object(df[cols].astype("string").fillna("\x00"), index=False)


def _assign_folds(df: pd.DataFrame, ambiguous: pd.Series) -> pd.Series:
    """Fold per row: 0 = first occurrence (daylight time), 1 = second (standard time)."""
    fold = pd.Series(0, index=df.index, dtype=int)
    if not ambiguous.any():
        return fold
    sub = df.loc[ambiguous].copy()
    sub["_key"] = _content_key(sub.drop(columns=["_ts"], errors="ignore"))
    sub = sub.sort_values("src_row", kind="stable")
    for _, grp in sub.groupby(["meter_id", "_ts"], sort=False):
        seen: dict[int, int] = {}  # content key -> fold of first row with that content
        for k, (idx, key) in enumerate(zip(grp.index, grp["_key"])):
            if k < 2:
                f = k
            else:
                f = seen.get(key, 1)
            seen.setdefault(key, f)
            fold.at[idx] = f
    return fold


def assign_time(
    df: pd.DataFrame,
    schema: ProfileSchema,
    tz: str,
    window: Window | None = None,
) -> pd.DataFrame:
    """Parse timestamps and place every row on the profile grid.

    Adds: ``ts_local`` (naive local datetime), ``fold``, ``local_date``, ``slot_index``,
    ``expected_slots``, ``ts_q``, ``row_status`` and ``row_reasons``.
    """
    check_timezone(tz)
    out = df.copy()
    status = pd.Series(codes.ACCEPTED, index=out.index, dtype=object)
    reasons = pd.Series("", index=out.index, dtype=object)
    ts_q = pd.Series(codes.VALID, index=out.index, dtype=object)

    def mark(mask: pd.Series, new_status: str, reason: str) -> None:
        mask = mask & (status == codes.ACCEPTED)
        status[mask] = new_status
        reasons[mask] = reasons[mask].map(lambda r: codes.add_reason(r, reason))

    if "meter_id" in out.columns:
        mark(out["meter_id"].isna() | (out["meter_id"].str.len() == 0), codes.REJECTED, codes.METER_ID_MISSING)

    ts = parse_local(out["ts"], schema.date_format)
    mark(ts.isna(), codes.REJECTED, codes.DATE_INVALID)

    # --- daylight saving: classify each parsed timestamp ----------------------
    ok = ts.notna()
    nonexistent = pd.Series(False, index=out.index)
    ambiguous = pd.Series(False, index=out.index)
    if ok.any():
        t = ts[ok]
        either = t.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").isna()
        gap = t.dt.tz_localize(tz, ambiguous=np.ones(len(t), dtype=bool), nonexistent="NaT").isna()
        nonexistent[ok] = gap.to_numpy()
        ambiguous[ok] = (either & ~gap).to_numpy()
    mark(nonexistent, codes.REJECTED, codes.NONEXISTENT_LOCAL_TIME)

    out["_ts"] = ts
    fold = _assign_folds(out, ambiguous & (status == codes.ACCEPTED))
    amb_ok = ambiguous & (status == codes.ACCEPTED)
    ts_q[amb_ok] = codes.VALID_WITH_WARNING
    reasons[amb_ok] = reasons[amb_ok].map(lambda r: codes.add_reason(r, codes.AMBIGUOUS_LOCAL_TIME))

    # --- grid position ---------------------------------------------------------
    local_date = ts.dt.normalize()
    slot = pd.Series(pd.NA, index=out.index, dtype="Int64")
    usable = status == codes.ACCEPTED
    if usable.any():
        t = ts[usable]
        if schema.step_minutes is None:
            on_grid = (t == t.dt.normalize()).to_numpy()
            slot_vals = np.zeros(len(t), dtype=np.int64)
            sub_grid = np.zeros(len(t), dtype=bool)
        else:
            aware = t.dt.tz_localize(tz, ambiguous=(fold[usable] == 0).to_numpy(), nonexistent="NaT")
            midnight = _local_midnight(t.dt.normalize(), tz)
            elapsed_s = (aware - midnight).dt.total_seconds().to_numpy()
            elapsed_min = elapsed_s / 60
            step = schema.step_minutes
            whole_minute = np.isclose(elapsed_s % 60, 0)
            on_grid = whole_minute & np.isclose(elapsed_min % step, 0)
            # an hourly profile may carry 15-minute rows: kept but not slotted
            sub_grid = (
                (schema.profile is Profile.INSTRUMENTATION)
                & ~on_grid & whole_minute & np.isclose(elapsed_min % 15, 0)
            )
            slot_vals = np.floor_divide(elapsed_min, step).astype(np.int64)
        idx = t.index
        mark(pd.Series(sub_grid, index=idx).reindex(out.index, fill_value=False),
             codes.UNSLOTTED, codes.SUBHOURLY_IN_HOURLY_PROFILE)
        mark(pd.Series(~on_grid & ~sub_grid, index=idx).reindex(out.index, fill_value=False),
             codes.REJECTED, codes.OFF_GRID)
        good = pd.Series(on_grid, index=idx)
        slot.loc[idx[good.to_numpy()]] = slot_vals[good.to_numpy()]

    # --- analysis window -------------------------------------------------------
    if window is not None:
        outside = pd.Series(False, index=out.index)
        if window.start is not None:
            outside |= ts < window.start
        if window.end is not None:
            outside |= ts >= window.end
        mark(outside & ts.notna(), codes.REJECTED, codes.OUT_OF_WINDOW)
        slot[status != codes.ACCEPTED] = pd.NA

    out = out.drop(columns=["_ts"])
    out["ts_local"] = ts
    out["fold"] = fold.where(ts.notna(), 0)
    out["local_date"] = local_date
    out["slot_index"] = slot
    exp = pd.Series(pd.NA, index=out.index, dtype="Int64")
    if local_date.notna().any():
        uniq = pd.Series(local_date.dropna().unique())
        per_day = dict(zip(uniq, expected_slots(uniq, tz, schema.step_minutes)))
        exp[local_date.notna()] = local_date[local_date.notna()].map(per_day).astype("int64")
    out["expected_slots"] = exp
    out["ts_q"] = ts_q.where(status != codes.REJECTED, codes.INVALID)
    out["row_status"] = status
    out["row_reasons"] = reasons
    return out
