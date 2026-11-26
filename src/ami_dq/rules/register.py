"""Cumulative registers: segmentation, anchors and value-conflict resolution (stages 6-7).

Input: a register-profile frame after ``timegrid.assign_time``, ``dedup.deduplicate`` and
``variables.init_variables``. Series are keyed by ``(meter_id, register)``: the supply id is
never used, so a meter replacement is always a separate series.

Segmentation (single-valued days only; days in a value conflict are left out)
------------------------------------------------------------------------------
Walking each series in date order, ``p`` = last kept reading, ``x`` = current, ``n`` = next raw:

* ``x > n + tol`` and ``p <= n + tol``         -> REGISTER_SPIKE    (x INVALID, excluded)
* ``x < p - tol`` and a register maximum is configured and ``p`` is near it
                                               -> REGISTER_ROLLOVER (new segment, WARNING)
* ``x < p - tol`` and ``x <= reset_floor``     -> REGISTER_RESET    (new segment, WARNING)
* ``x < p - tol`` and ``n >= p - tol``          -> REGISTER_DECREASE (x INVALID, excluded)
* ``x < p - tol`` otherwise                    -> REGISTER_ROLLBACK (new segment, x SUSPECT)
* ``x - p`` above the physical maximum for the elapsed hours (only when known)
                                               -> REGISTER_JUMP     (x INVALID; new segment after it)

Anchors
-------
A reading can be the reference of a conflict only if it is on a single-valued day, has
quality VALID / VALID_WITH_WARNING for that register, is within ``max_neighbor_gap_days`` and
has no segment start between it and the conflict day. Resolved conflicts are never anchors.

Conflicts
---------
Candidates are whole received rows; registers of different rows are never combined.
Monotonic bounds only *eliminate* candidates. Evidence tie-breakers: interval-profile energy
(``EVIDENCE_LP1``) and tariff sum (``EVIDENCE_TARIFF_SUM``). Heuristics are off by default; when
enabled they pick a *received* candidate (never a computed number) and the result is SUSPECT.
Without a selection one representative row is kept so the slot still counts as received, the
differing variables become CONFLICT, and every candidate is listed in the conflicts table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import codes
from ..schema import MEASURED_COLUMNS, Profile, ProfileSchema
from ..timegrid import _local_midnight
from ..variables import USABLE, set_quality

REGISTERS = MEASURED_COLUMNS[Profile.REGISTER]
TARIFFS = ("kwh_t1", "kwh_t2", "kwh_t3")


@dataclass(frozen=True)
class RegisterConfig:
    tolerance_kwh: float = 0.001
    reset_floor_kwh: float = 1.0
    max_neighbor_gap_days: int = 7
    heuristic_tiebreak: bool = False
    rollover_margin_frac: float = 0.01
    tariff_tol_kwh: float = 0.01
    rel_tol: float = 0.02
    abs_tol_kwh: float = 0.05
    separation_factor: float = 2.0


@dataclass
class RegisterLimits:
    """Per-meter physical parameters (filled by ``ami_dq.limits`` in stage 5).

    ``p_max_kw``: maximum physically possible power; enables REGISTER_JUMP.
    ``register_max_kwh``: register capacity; enables REGISTER_ROLLOVER.
    Meters absent from a mapping have UNKNOWN limits and the rule is not applied.
    """

    p_max_kw: dict[str, float] = field(default_factory=dict)
    register_max_kwh: dict[str, float] = field(default_factory=dict)


@dataclass
class RegisterResult:
    frame: pd.DataFrame
    segments: pd.DataFrame
    conflicts: pd.DataFrame


SEGMENT_COLUMNS = ["meter_id", "register", "segment_no", "start_date", "end_date", "opened_by", "n_readings"]
CONFLICT_COLUMNS = [
    "conflict_id", "profile", "meter_id", "local_date", "slot_index", "candidates", "anchors", "tests",
    "decision", "decision_basis", "selected_src_row", "representative_src_row", "variables_in_conflict",
]


def _hours(d0: pd.Timestamp, d1: pd.Timestamp, tz: str) -> float:
    m = _local_midnight(pd.Series([d0, d1]), tz)
    return (m.iloc[1] - m.iloc[0]).total_seconds() / 3600


# --------------------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------------------

def _midnight_hours(dates: pd.Series, tz: str) -> np.ndarray:
    """Hours since the epoch of each local midnight, so hours(a, b) = H[b] - H[a] including DST."""
    m = _local_midnight(dates.reset_index(drop=True), tz)
    return (m.dt.tz_convert("UTC").dt.tz_localize(None) - pd.Timestamp(0)).dt.total_seconds().to_numpy() / 3600


def _segment_series(vals: np.ndarray, hours: np.ndarray, cfg: RegisterConfig, p_max: float | None,
                    reg_max: float | None):
    """Return per-point (decision, reason, segment_no) and the list of segment starts."""
    n = len(vals)
    decision = ["KEEP"] * n
    reason = [""] * n
    seg = [0] * n
    starts = [(0, codes.SEGMENT_START)]
    cur_seg = 0
    last = None
    pending_new_segment = None
    tol = cfg.tolerance_kwh
    for i in range(n):
        x = vals[i]
        if pending_new_segment is not None:
            cur_seg += 1
            starts.append((i, pending_new_segment))
            pending_new_segment = None
            last = None
        if last is None:
            seg[i] = cur_seg
            last = i
            continue
        p = vals[last]
        nxt = vals[i + 1] if i + 1 < n else None
        if nxt is not None and x > nxt + tol and p <= nxt + tol:
            decision[i], reason[i], seg[i] = "EXCLUDE", codes.REGISTER_SPIKE, cur_seg
            continue
        if x < p - tol:
            if reg_max is not None and p >= reg_max * (1 - cfg.rollover_margin_frac):
                cur_seg += 1
                starts.append((i, codes.REGISTER_ROLLOVER))
                decision[i], reason[i] = "WARN", codes.REGISTER_ROLLOVER
            elif x <= cfg.reset_floor_kwh:
                cur_seg += 1
                starts.append((i, codes.REGISTER_RESET))
                decision[i], reason[i] = "WARN", codes.REGISTER_RESET
            elif nxt is not None and nxt >= p - tol:
                decision[i], reason[i], seg[i] = "EXCLUDE", codes.REGISTER_DECREASE, cur_seg
                continue
            else:
                cur_seg += 1
                starts.append((i, codes.REGISTER_ROLLBACK))
                decision[i], reason[i] = "SUSPECT", codes.REGISTER_ROLLBACK
            seg[i] = cur_seg
            last = i
            continue
        if p_max is not None and x - p > p_max * (hours[i] - hours[last]) + tol:
            decision[i], reason[i], seg[i] = "EXCLUDE", codes.REGISTER_JUMP, cur_seg
            pending_new_segment = codes.REGISTER_JUMP
            continue
        seg[i] = cur_seg
        last = i
    return decision, reason, seg, starts


def segment_registers(df: pd.DataFrame, cfg: RegisterConfig, limits: RegisterLimits, tz: str,
                      registers=REGISTERS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Segment every (meter, register) series. Returns (frame, segments table, series points)."""
    out = df.copy()
    single = (out["row_status"] == codes.ACCEPTED) & ~out["row_reasons"].fillna("").str.contains(
        codes.DUP_VALUE_CONFLICT, regex=False)
    seg_parts, point_parts = [], []
    quality_of = {"EXCLUDE": codes.INVALID, "SUSPECT": codes.SUSPECT, "WARN": codes.VALID_WITH_WARNING}
    for r in registers:
        if r not in out.columns:
            continue
        out[f"{r}_segment"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        pts = out.loc[single & out[f"{r}_q"].isin(USABLE), ["meter_id", "local_date", r]]
        if pts.empty:
            continue
        pts = pts.sort_values(["meter_id", "local_date"], kind="stable").rename(columns={r: "value"})
        pts["hours"] = _midnight_hours(pts["local_date"], tz)
        pts["segment_no"], pts["decision"], pts["reason"], pts["is_segment_start"] = 0, "KEEP", "", False

        # fast path: only series with a decrease or a physically impossible increase need the walk
        g = pts.groupby("meter_id", sort=False)
        dv, dh = g["value"].diff(), g["hours"].diff()
        needs = set(pts.loc[dv < -cfg.tolerance_kwh, "meter_id"])
        if limits.p_max_kw:
            pmax = pts["meter_id"].map(limits.p_max_kw)
            needs |= set(pts.loc[pmax.notna() & (dv > pmax * dh + cfg.tolerance_kwh), "meter_id"])

        walked_segments = []
        for meter in sorted(needs):
            sub = pts[pts["meter_id"] == meter]
            dec, rea, seg, starts = _segment_series(
                sub["value"].to_numpy(), sub["hours"].to_numpy(), cfg,
                limits.p_max_kw.get(meter), limits.register_max_kwh.get(meter))
            pts.loc[sub.index, "decision"] = dec
            pts.loc[sub.index, "reason"] = rea
            pts.loc[sub.index, "segment_no"] = seg
            start_pos = [i for i, _ in starts[1:]]
            pts.loc[sub.index[start_pos], "is_segment_start"] = True
            dates = sub["local_date"].tolist()
            for s_no, (start_i, why) in enumerate(starts):
                end_i = starts[s_no + 1][0] - 1 if s_no + 1 < len(starts) else len(sub) - 1
                walked_segments.append({"meter_id": meter, "register": r, "segment_no": s_no,
                                        "start_date": dates[start_i], "end_date": dates[end_i],
                                        "opened_by": why, "n_readings": end_i - start_i + 1})

        simple = pts[~pts["meter_id"].isin(needs)].groupby("meter_id", sort=True).agg(
            start_date=("local_date", "min"), end_date=("local_date", "max"), n_readings=("value", "size"))
        simple = simple.reset_index().assign(register=r, segment_no=0, opened_by=codes.SEGMENT_START)
        seg_parts.append(pd.concat([simple, pd.DataFrame(walked_segments)], ignore_index=True))

        out.loc[pts.index, f"{r}_segment"] = pts["segment_no"].to_numpy()
        for (d, why), h in pts[pts["decision"] != "KEEP"].groupby(["decision", "reason"]):
            set_quality(out, h.index, r, quality_of[d], why, clear_value=(d == "EXCLUDE"))
        point_parts.append(pts.assign(register=r, row_index=pts.index)[
            ["meter_id", "register", "local_date", "value", "segment_no", "decision", "row_index",
             "is_segment_start"]])

    segments = (pd.concat(seg_parts, ignore_index=True)[SEGMENT_COLUMNS]
                .sort_values(["meter_id", "register", "segment_no"], kind="stable").reset_index(drop=True)
                if seg_parts else pd.DataFrame(columns=SEGMENT_COLUMNS))
    points = pd.concat(point_parts, ignore_index=True) if point_parts else pd.DataFrame(
        columns=["meter_id", "register", "local_date", "value", "segment_no", "decision", "row_index",
                 "is_segment_start"])
    return out, segments, points


# --------------------------------------------------------------------------------------
# Conflict resolution
# --------------------------------------------------------------------------------------

def _fmt(x) -> str:
    return "null" if x is None or (isinstance(x, float) and np.isnan(x)) else format(float(x), ".15g")


def _anchors(by_series: dict, meter: str, reg: str, day: pd.Timestamp, frame: pd.DataFrame,
             cfg: RegisterConfig):
    """(prev, next, boundary) for one register of one meter. prev/next are dicts or None."""
    p = by_series.get((meter, reg))
    if p is None or p.empty:
        return None, None, False
    q = frame.loc[p["row_index"], f"{reg}_q"].to_numpy()
    eligible = p[np.isin(q, USABLE) & (p["decision"] != "EXCLUDE") & (p["decision"] != "SUSPECT")]
    gap = pd.Timedelta(days=cfg.max_neighbor_gap_days)
    before = eligible[(eligible["local_date"] < day) & (eligible["local_date"] >= day - gap)]
    after = eligible[(eligible["local_date"] > day) & (eligible["local_date"] <= day + gap)]
    prev = before.iloc[-1].to_dict() if len(before) else None
    nxt = after.iloc[0].to_dict() if len(after) else None
    starts = p.loc[p["is_segment_start"], "local_date"]
    boundary = False
    if prev is not None and ((starts > prev["local_date"]) & (starts <= day)).any():
        boundary = True
    if nxt is not None and ((starts > day) & (starts <= nxt["local_date"])).any():
        boundary = True
    return prev, nxt, boundary


def _lp1_expected(lp1_daily: pd.DataFrame | None, meter: str, prev: dict, day: pd.Timestamp):
    """prev value + interval-profile energy of every day in [prev_date, day), if all complete."""
    if lp1_daily is None or prev is None:
        return None
    days = pd.date_range(prev["local_date"], day - pd.Timedelta(days=1), freq="D")
    d = lp1_daily[(lp1_daily["meter_id"] == meter) & lp1_daily["local_date"].isin(days)]
    if len(d) != len(days) or not d["complete"].all():
        return None
    return float(prev["value"]) + float(d["kwh"].sum()), float(d["kwh"].sum())


def resolve_conflicts(df: pd.DataFrame, points: pd.DataFrame, schema: ProfileSchema, cfg: RegisterConfig,
                      limits: RegisterLimits, tz: str, lp1_daily: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve VALUE duplicate groups. ``lp1_daily`` (optional): meter_id, local_date, kwh, complete."""
    out = df.copy()
    measured = [v for v in schema.measured if v in out.columns]
    is_register = schema.profile is Profile.REGISTER
    pending = out[(out["row_status"] == codes.ACCEPTED)
                  & out["row_reasons"].fillna("").str.contains(codes.DUP_VALUE_CONFLICT, regex=False)]
    records = []
    by_series = {k: g.sort_values("local_date") for k, g in points.groupby(["meter_id", "register"])} if len(pending) else {}
    for gid, grp in pending.sort_values(["src_file", "src_row"], kind="stable").groupby("dup_group_id", sort=True):
        refs = (grp["src_file"].astype(str) + ":" + grp["src_row"].astype(str)).tolist()
        meter, day = grp["meter_id"].iloc[0], grp["local_date"].iloc[0]
        differing = [v for v in measured if grp[v].round(9).nunique(dropna=False) > 1]
        cand_txt = "; ".join(f"{ref}{{" + ",".join(f"{v}={_fmt(val)}" for v, val in zip(measured, row)) + "}"
                             for ref, row in zip(refs, grp[measured].to_numpy()))
        anchors_txt, tests = [], []
        decision, basis, selected = codes.CONFLICT_UNRESOLVED, codes.BASIS_NONE, None

        if is_register:
            eliminated: dict[str, set] = {}
            onesided = False
            no_context = []
            boundary_hit = False
            first_prev = first_next = None
            regs = [v for v in differing if v in REGISTERS]
            for r in regs:
                prev, nxt, boundary = _anchors(by_series, meter, r, day, out, cfg)
                anchors_txt.append(
                    f"{r}: prev=" + (f"{prev['local_date'].date()}@{_fmt(prev['value'])}(seg{prev['segment_no']})" if prev else "none")
                    + " next=" + (f"{nxt['local_date'].date()}@{_fmt(nxt['value'])}(seg{nxt['segment_no']})" if nxt else "none"))
                if boundary:
                    boundary_hit = True
                    tests.append(f"{r}: segment boundary between anchors")
                    continue
                if prev is None and nxt is None:
                    no_context.append(r)
                    tests.append(f"{r}: no anchor within {cfg.max_neighbor_gap_days} days")
                    continue
                if r == "kwh_total" and first_prev is None:
                    first_prev, first_next = prev, nxt
                onesided |= (prev is None) or (nxt is None)
                p_max = limits.p_max_kw.get(meter)
                elim = set()
                for ref, x in zip(refs, grp[r].to_numpy()):
                    if np.isnan(x):
                        continue
                    lo = prev["value"] - cfg.tolerance_kwh if prev else -np.inf
                    hi = nxt["value"] + cfg.tolerance_kwh if nxt else np.inf
                    bad = x < lo or x > hi
                    if not bad and p_max is not None:
                        if prev and x - prev["value"] > p_max * _hours(prev["local_date"], day, tz) + cfg.tolerance_kwh:
                            bad = True
                        if nxt and nxt["value"] - x > p_max * _hours(day, nxt["local_date"], tz) + cfg.tolerance_kwh:
                            bad = True
                    if bad:
                        elim.add(ref)
                eliminated[r] = elim
                tests.append(f"{r}: monotonic bounds eliminate [{', '.join(sorted(elim))}]")
            survivors = [ref for ref in refs if not any(ref in e for e in eliminated.values())]

            if boundary_hit:
                decision = codes.CONFLICT_AT_SEGMENT_BOUNDARY
            elif regs and len(no_context) == len(regs):
                decision = codes.CONFLICT_NO_CONTEXT
            elif not survivors:
                nonempty = [e for e in eliminated.values() if e]
                decision = (codes.CONFLICT_INCONSISTENT_REGISTERS
                            if not any(e == set(refs) for e in nonempty) else codes.CONFLICT_ALL_ELIMINATED)
            elif len(survivors) == 1 and eliminated and any(eliminated.values()):
                decision, selected = codes.SELECTED, survivors[0]
                basis = codes.BASIS_EVIDENCE_MONOTONIC_ONESIDED if onesided else codes.BASIS_EVIDENCE_MONOTONIC
            else:
                pick = None
                sub = grp[[ref in survivors for ref in refs]]
                sub_refs = [ref for ref in refs if ref in survivors]
                # evidence 1: interval-profile energy
                if "kwh_total" in differing:
                    exp = _lp1_expected(lp1_daily, meter, first_prev, day)
                    if exp is not None:
                        expected, energy = exp
                        tol = max(cfg.rel_tol * energy, cfg.abs_tol_kwh)
                        dev = np.abs(sub["kwh_total"].to_numpy() - expected)
                        within = dev <= tol
                        far = dev > cfg.separation_factor * tol
                        tests.append(f"LP1: expected {_fmt(expected)} tol {_fmt(tol)} deviations "
                                     + ", ".join(f"{r_}={_fmt(d_)}" for r_, d_ in zip(sub_refs, dev)))
                        if within.sum() == 1 and (within | far).all():
                            pick, basis = sub_refs[int(np.argmax(within))], codes.BASIS_EVIDENCE_LP1
                    else:
                        tests.append("LP1: not applicable (no complete interval energy for the span)")
                # evidence 2: tariff sum
                if pick is None and all(t in out.columns for t in (*TARIFFS, "kwh_total")):
                    vals = sub[["kwh_total", *TARIFFS]].to_numpy()
                    complete = ~np.isnan(vals).any(axis=1)
                    ok = complete & (np.abs(vals[:, 0] - vals[:, 1:].sum(axis=1)) <= cfg.tariff_tol_kwh)
                    tests.append("TARIFF_SUM: consistent=[" + ", ".join(r_ for r_, o in zip(sub_refs, ok) if o) + "]")
                    if complete.all() and ok.sum() == 1:
                        pick, basis = sub_refs[int(np.argmax(ok))], codes.BASIS_EVIDENCE_TARIFF_SUM
                # heuristics (off by default): always a received candidate, always SUSPECT
                if pick is None and cfg.heuristic_tiebreak and first_prev is not None and "kwh_total" in differing:
                    if first_next is not None:
                        span = (first_next["local_date"] - first_prev["local_date"]).days
                        frac = (day - first_prev["local_date"]).days / span
                        target = first_prev["value"] + (first_next["value"] - first_prev["value"]) * frac
                        basis_h = codes.BASIS_HEURISTIC_INTERPOLATION
                    else:
                        pp = by_series[(meter, "kwh_total")]
                        pp = pp[(pp["segment_no"] == first_prev["segment_no"]) & (pp["decision"] != "EXCLUDE")]
                        inc = (pp["value"].diff() / pp["local_date"].diff().dt.days).dropna()
                        med = float(inc.median()) if len(inc) else 0.0
                        target = first_prev["value"] + med * (day - first_prev["local_date"]).days
                        basis_h = codes.BASIS_HEURISTIC_MEDIAN
                    dev = np.abs(sub["kwh_total"].to_numpy() - target)
                    pick, basis = sub_refs[int(np.argmin(dev))], basis_h
                    tests.append(f"HEURISTIC: target {_fmt(target)} (not a reading; used only to pick a candidate)")
                if pick is not None:
                    decision, selected = codes.SELECTED, pick
        else:
            tests.append("non-cumulative profile: no monotonic evidence available")

        rep_ref = selected if selected is not None else refs[0]
        rep_idx = grp.index[refs.index(rep_ref)]
        others = [i for i, ref in zip(grp.index, refs) if ref != rep_ref]
        reject_reason = codes.CONFLICT_NOT_SELECTED if selected is not None else codes.CONFLICT_CANDIDATE
        out.loc[others, "row_status"] = codes.REJECTED
        out.loc[others, "slot_index"] = pd.NA
        out.loc[others, "row_reasons"] = out.loc[others, "row_reasons"].map(lambda r: codes.add_reason(r, reject_reason))
        out.loc[others, "dup_ref"] = rep_ref
        for v in differing:
            if selected is not None:
                q = codes.SUSPECT if basis.startswith("HEURISTIC") else codes.VALID_WITH_WARNING
                set_quality(out, [rep_idx], v, q, basis)
            else:
                set_quality(out, [rep_idx], v, codes.CONFLICT, decision, clear_value=True, force=True)
        records.append({
            "conflict_id": gid, "profile": schema.profile.value, "meter_id": meter, "local_date": day,
            "slot_index": grp["slot_index"].iloc[0], "candidates": cand_txt, "anchors": " | ".join(anchors_txt),
            "tests": " | ".join(tests), "decision": decision, "decision_basis": basis,
            "selected_src_row": selected, "representative_src_row": rep_ref,
            "variables_in_conflict": ";".join(differing),
        })
    return out, pd.DataFrame.from_records(records, columns=CONFLICT_COLUMNS)


def process_registers(df: pd.DataFrame, schema: ProfileSchema, tz: str, cfg: RegisterConfig | None = None,
                      limits: RegisterLimits | None = None, lp1_daily: pd.DataFrame | None = None) -> RegisterResult:
    """Segmentation (register profile only) followed by conflict resolution."""
    cfg = cfg or RegisterConfig()
    limits = limits or RegisterLimits()
    if schema.profile is Profile.REGISTER:
        regs = [r for r in REGISTERS if r in schema.measured]
        frame, segments, points = segment_registers(df, cfg, limits, tz, regs)
    else:
        frame, segments = df.copy(), pd.DataFrame(columns=SEGMENT_COLUMNS)
        points = pd.DataFrame(columns=["meter_id", "register", "local_date", "value", "segment_no", "decision",
                                       "row_index", "is_segment_start"])
    frame, conflicts = resolve_conflicts(frame, points, schema, cfg, limits, tz, lp1_daily)
    return RegisterResult(frame, segments, conflicts)
