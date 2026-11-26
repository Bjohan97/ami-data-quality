"""Cross-profile checks (stage 9).

X1 - reconciliation: for a meter and day D, the register increment R(D+1) - R(D) must match the
     interval energy of D (interval-beginning timestamps, register read at 00:00). Applied only
     when the interval day is complete and valid and both register readings are usable and in
     the same register segment. A mismatch is a WARNING (``LP1_LP2_MISMATCH``) on the register
     reading of D+1; the reconciliation table keeps every comparison.
X2 - presence: whether each meter appears in each profile on each day (informative).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import codes
from .config import ReconciliationSettings
from .variables import USABLE, set_quality

LP1_LP2_MISMATCH = "LP1_LP2_MISMATCH"
RECON_COLUMNS = ["meter_id", "local_date", "interval_kwh", "register_start", "register_end", "register_delta",
                 "difference", "tolerance", "status"]


def interval_daily(frame: pd.DataFrame, md: pd.DataFrame, var: str = "kwh_import") -> pd.DataFrame:
    """Daily interval energy per meter. ``complete`` = every expected slot received and valid."""
    acc = frame[(frame["row_status"] == codes.ACCEPTED) & frame[f"{var}_q"].isin(USABLE)]
    kwh = acc.groupby(["meter_id", "local_date"])[var].sum().rename("kwh").reset_index()
    out = md[["meter_id", "local_date", "valid", "expected_slots"]].merge(kwh, on=["meter_id", "local_date"],
                                                                          how="left")
    out["kwh"] = out["kwh"].fillna(0.0)
    out["complete"] = out["valid"] == out["expected_slots"]
    return out[["meter_id", "local_date", "kwh", "complete"]]


def reconcile(register_frame: pd.DataFrame, daily: pd.DataFrame, cfg: ReconciliationSettings,
              register: str = "kwh_total", max_span_days: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each register increment with the interval energy of the days it covers.

    Consecutive usable readings of the same segment are paired. A pair spanning k > 1 days
    (missing register days) is compared with the sum of the k interval days, only if all of
    them are complete; such rows carry the note ``MULTI_DAY_DELTA``.
    """
    out = register_frame.copy()
    use = out[(out["row_status"] == codes.ACCEPTED) & out[f"{register}_q"].isin(USABLE)]
    seg_col = f"{register}_segment"
    r = use[["meter_id", "local_date", register]].assign(
        seg=use[seg_col] if seg_col in use.columns else 0, idx=use.index).sort_values(["meter_id", "local_date"])
    nxt = r.groupby("meter_id").shift(-1)
    pair = r.assign(next_date=nxt["local_date"], next_value=nxt[register], next_seg=nxt["seg"], next_idx=nxt["idx"])
    span = (pair["next_date"] - pair["local_date"]).dt.days
    pair = pair[(span >= 1) & (span <= max_span_days) & (pair["next_seg"] == pair["seg"])].assign(span=span)
    if pair.empty:
        return out, pd.DataFrame(columns=[*RECON_COLUMNS, "span_days", "note"])
    # expand each pair to the interval days it covers and require every one to be complete
    exp = pair.loc[pair.index.repeat(pair["span"].astype(int))].copy()
    exp["day"] = exp["local_date"] + pd.to_timedelta(exp.groupby(level=0).cumcount(), unit="D")
    exp = exp.reset_index().rename(columns={"index": "pair_id"})
    d = daily.rename(columns={"local_date": "day"})
    exp = exp.merge(d, on=["meter_id", "day"], how="left")
    per_pair = exp.groupby("pair_id").agg(kwh=("kwh", "sum"), complete=("complete", lambda s: bool(s.fillna(False).all())))
    comp = pair.join(per_pair, how="inner")
    comp = comp[comp["complete"]]
    if comp.empty:
        return out, pd.DataFrame(columns=[*RECON_COLUMNS, "span_days", "note"])
    delta = comp["next_value"] - comp[register]
    tol = np.maximum(cfg.rel_tol * comp["kwh"], cfg.abs_tol_kwh)
    diff = delta - comp["kwh"]
    status = np.where(diff.abs() > tol, "MISMATCH", "OK")
    table = pd.DataFrame({"meter_id": comp["meter_id"], "local_date": comp["local_date"], "interval_kwh": comp["kwh"],
                          "register_start": comp[register], "register_end": comp["next_value"],
                          "register_delta": delta, "difference": diff, "tolerance": tol, "status": status,
                          "span_days": comp["span"].astype(int),
                          "note": np.where(comp["span"] > 1, "MULTI_DAY_DELTA", "")})
    bad_idx = comp.loc[status == "MISMATCH", "next_idx"].astype(int).tolist()
    set_quality(out, bad_idx, register, codes.VALID_WITH_WARNING, LP1_LP2_MISMATCH)
    return out, table.sort_values(["meter_id", "local_date"]).reset_index(drop=True)


def presence(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """meter_id, local_date and one boolean column per profile (ACCEPTED rows only)."""
    parts = []
    for name, f in frames.items():
        acc = f.loc[f["row_status"] == codes.ACCEPTED, ["meter_id", "local_date"]].drop_duplicates()
        parts.append(acc.assign(**{f"in_{name}": True}))
    if not parts:
        return pd.DataFrame(columns=["meter_id", "local_date"])
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["meter_id", "local_date"], how="outer")
    flag_cols = [c for c in out.columns if c.startswith("in_")]
    out[flag_cols] = out[flag_cols].fillna(False).astype(bool)
    return out.sort_values(["meter_id", "local_date"]).reset_index(drop=True)
