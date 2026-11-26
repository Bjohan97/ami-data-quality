"""Duplicate handling and supply-identifier resolution (stage 3 of the design).

Duplicates are rows of the same profile that fall into the same slot
``(meter_id, local_date, slot_index)``. Only ACCEPTED rows take part. Three kinds:

* **EXACT**   - every original column is identical (text, after trimming). The copy with the
  lowest ``(src_file, src_row)`` is kept; the others are REJECTED with ``DUP_EXACT``.
* **METADATA** - every measured variable is identical (numerically when both values parse as
  numbers, ``0.12 == 0.120``), but another column differs (supply id, status, number format).
  One row is kept and flagged ``DUP_METADATA_CONFLICT``; the others are REJECTED with
  ``DUP_METADATA``. Every observed value is listed in the duplicates table.
* **VALUE**   - at least one measured variable differs. All distinct rows stay ACCEPTED and
  are flagged ``DUP_VALUE_CONFLICT``; the conflict is resolved (or kept) in stage 4.

Nothing is dropped silently: every rejected row keeps its full original content and a
``dup_ref`` pointing to the row it duplicates; rows in = rows kept + rows rejected.

Supply identifiers are never rewritten. ``resolve_supply`` adds ``supply_id_selected`` and
returns a per-meter resolution table (UNIQUE / MASTER_DATA / CROSS_PROFILE / NONE).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from . import codes
from .schema import ProfileSchema

SLOT_KEY = ["meter_id", "local_date", "slot_index"]
_NULL = "\x00"


@dataclass
class DedupResult:
    frame: pd.DataFrame        # all input rows, with updated row_status / row_reasons
    duplicates: pd.DataFrame   # one row per duplicate group


def _src_ref(df: pd.DataFrame) -> pd.Series:
    return df["src_file"].astype(str) + ":" + df["src_row"].astype(str)


def _text(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().fillna(_NULL)


def _measure(s: pd.Series) -> pd.Series:
    """Normalised measurement: the float value if the text parses as a number, else the text."""
    text = _text(s)
    num = pd.to_numeric(text.where(text != _NULL), errors="coerce")
    as_num = num.map(lambda x: format(float(x), ".15g"), na_action="ignore")
    return as_num.astype("string").fillna(text)


def _row_hash(parts: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(parts, index=False)


def deduplicate(df: pd.DataFrame, schema: ProfileSchema) -> DedupResult:
    out = df.copy()
    out["dup_group_id"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["dup_type"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["dup_ref"] = pd.Series(pd.NA, index=out.index, dtype="string")

    measured = [c for c in schema.measured if c in out.columns]
    meta = [c for c in ("supply_id_raw", "status") if c in out.columns]

    acc = out[out["row_status"] == codes.ACCEPTED]
    size = acc.groupby(SLOT_KEY, dropna=False)["src_row"].transform("size")
    multi = acc[size > 1].sort_values(["src_file", "src_row"], kind="stable")
    empty = pd.DataFrame(columns=[
        "dup_group_id", "meter_id", "local_date", "slot_index", "ts_local", "fold", "dup_type",
        "n_rows", "src_rows", "kept_src_rows", "differing_columns", "supply_ids_observed", "statuses_observed",
    ])
    if multi.empty:
        return DedupResult(out, empty)

    multi = multi.copy()
    multi["_ref"] = _src_ref(multi)
    content_cols = ["meter_id", *meta, *measured]
    multi["_ck"] = _row_hash(pd.DataFrame({c: _text(multi[c]) for c in content_cols}))
    multi["_mk"] = _row_hash(pd.DataFrame({c: _measure(multi[c]) for c in measured})) if measured else 0
    gid = multi.groupby(SLOT_KEY, dropna=False, sort=True).ngroup()
    multi["_gid"] = "D" + gid.astype(str).str.zfill(6)

    # 1) exact copies
    exact = multi.duplicated(["_gid", "_ck"], keep="first")
    first_ck = multi[~exact].set_index(["_gid", "_ck"])["_ref"]
    # 2) same measurements, different metadata (among rows that are not exact copies)
    rem = multi[~exact]
    meta_dup = rem.duplicated(["_gid", "_mk"], keep="first")
    first_mk = rem[~meta_dup].set_index(["_gid", "_mk"])["_ref"]
    survivors = rem[~meta_dup]
    n_surv = survivors.groupby("_gid").size()
    had_meta = rem[meta_dup].groupby("_gid").size()

    def gtype(g: str) -> str:
        if n_surv.get(g, 0) > 1:
            return codes.DUP_TYPE_VALUE
        return codes.DUP_TYPE_METADATA if had_meta.get(g, 0) else codes.DUP_TYPE_EXACT

    types = {g: gtype(g) for g in multi["_gid"].unique()}
    multi["_type"] = multi["_gid"].map(types)

    def flag(idx, status: str | None, reason: str, ref: pd.Series | None = None) -> None:
        if len(idx) == 0:
            return
        if status is not None:
            out.loc[idx, "row_status"] = status
            out.loc[idx, "slot_index"] = pd.NA
        out.loc[idx, "row_reasons"] = out.loc[idx, "row_reasons"].map(lambda r: codes.add_reason(r, reason))
        if ref is not None:
            out.loc[idx, "dup_ref"] = ref.to_numpy()

    ex = multi[exact]
    flag(ex.index, codes.REJECTED, codes.DUP_EXACT,
         pd.Series([first_ck.loc[(g, k)] for g, k in zip(ex["_gid"], ex["_ck"])]))
    md = rem[meta_dup]
    flag(md.index, codes.REJECTED, codes.DUP_METADATA,
         pd.Series([first_mk.loc[(g, k)] for g, k in zip(md["_gid"], md["_mk"])]))
    surv_type = survivors["_gid"].map(types)
    flag(survivors.index[surv_type == codes.DUP_TYPE_METADATA], None, codes.DUP_METADATA_CONFLICT)
    flag(survivors.index[surv_type == codes.DUP_TYPE_VALUE], None, codes.DUP_VALUE_CONFLICT)
    out.loc[multi.index, "dup_group_id"] = multi["_gid"]
    out.loc[multi.index, "dup_type"] = multi["_type"]

    # --- duplicates table ---------------------------------------------------------
    survivor_refs = survivors.groupby("_gid")["_ref"].agg(";".join)
    compare_cols = [*meta, *measured]

    def differing(g: pd.DataFrame) -> str:
        return ";".join(c for c in compare_cols if _text(g[c]).nunique() > 1)

    def observed(g: pd.DataFrame, col: str) -> str:
        if col not in g.columns:
            return ""
        vals = _text(g[col]).replace(_NULL, "<null>")
        return ";".join(sorted(vals.unique()))

    records = []
    for g, grp in multi.groupby("_gid", sort=True):
        first = grp.iloc[0]
        records.append({
            "dup_group_id": g,
            "meter_id": first["meter_id"],
            "local_date": first["local_date"],
            "slot_index": first["slot_index"],
            "ts_local": first["ts_local"],
            "fold": first["fold"],
            "dup_type": types[g],
            "n_rows": len(grp),
            "src_rows": ";".join(grp["_ref"]),
            "kept_src_rows": survivor_refs.get(g, ""),
            "differing_columns": differing(grp),
            "supply_ids_observed": observed(grp, "supply_id_raw"),
            "statuses_observed": observed(grp, "status"),
        })
    return DedupResult(out, pd.DataFrame.from_records(records, columns=empty.columns))


def rejected_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rejected rows with their full original content (for the rejected-rows report)."""
    return df[df["row_status"] == codes.REJECTED].copy()


# --- supply-identifier resolution ----------------------------------------------------

_TRAILING_DIGITS = re.compile(r"^(.*?)(\d+)$")


def canonical_supply(raw) -> str | None:
    """Comparison form of a supply id: trimmed, upper-case, no leading zeros in the trailing
    digit run (``0000012345`` == ``12345``, ``S-0012345`` == ``S-12345``). Used only to
    compare identifiers; the raw value is always kept."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or raw is pd.NA:
        return None
    t = str(raw).strip().upper()
    if not t:
        return None
    m = _TRAILING_DIGITS.match(t)
    if m:
        return m.group(1) + (m.group(2).lstrip("0") or "0")
    return t


SUPPLY_TABLE_COLUMNS = [
    "meter_id", "period_start", "period_end", "supply_ids_observed", "n_candidates",
    "supply_id_selected", "selection_method", "flag", "reason", "suggested_supply_id",
]


def _evidence_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Received rows usable as identifier evidence: accepted rows and duplicate copies."""
    if "supply_id_raw" not in df.columns:
        return df.iloc[0:0]
    dup = df["row_reasons"].fillna("").str.contains("DUP_", regex=False)
    keep = df["local_date"].notna() & ((df["row_status"] == codes.ACCEPTED) | dup)
    return df.loc[keep, ["meter_id", "supply_id_raw", "local_date"]]


def resolve_supply(
    frames: dict[str, pd.DataFrame],
    master: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Resolve the supply identifier of every meter across profiles.

    ``frames`` maps a profile name to its (deduplicated) frame. ``master`` optionally maps
    meter_id -> supply id from master data. Returns the resolution table and copies of the
    frames with a ``supply_id_selected`` column (empty when ambiguous).
    """
    parts = []
    for name, df in frames.items():
        ev = _evidence_rows(df)
        if len(ev):
            parts.append(ev.assign(profile=name))
    if not parts:
        empty_frames = {k: v.assign(supply_id_selected=pd.Series(pd.NA, index=v.index, dtype="string"))
                        for k, v in frames.items()}
        return pd.DataFrame(columns=SUPPLY_TABLE_COLUMNS), empty_frames
    obs = pd.concat(parts, ignore_index=True)
    obs["canon"] = obs["supply_id_raw"].map(canonical_supply)
    obs = obs[obs["canon"].notna()]

    records = []
    for meter, g in obs.groupby("meter_id", sort=True):
        cands = sorted(g["canon"].unique())
        days = g.groupby("canon")["local_date"].nunique()
        desc = []
        for (prof, canon), h in g.groupby(["profile", "canon"], sort=True):
            raws = ",".join(sorted(h["supply_id_raw"].astype(str).str.strip().unique()))
            desc.append(f"{prof}:{canon}[{raws}]x{h['local_date'].nunique()}d")
        rec = {
            "meter_id": meter,
            "period_start": g["local_date"].min(),
            "period_end": g["local_date"].max(),
            "supply_ids_observed": ";".join(desc),
            "n_candidates": len(cands),
            "supply_id_selected": None,
            "selection_method": codes.METHOD_NONE,
            "flag": codes.SUPPLY_AMBIGUOUS,
            "reason": "",
            "suggested_supply_id": None,
        }
        if len(cands) == 1:
            rec.update(supply_id_selected=cands[0], selection_method=codes.METHOD_UNIQUE,
                       flag=codes.SUPPLY_UNIQUE, reason="single identifier observed")
        elif master is not None and meter in master:
            m = canonical_supply(master[meter])
            if m in cands:
                rec.update(supply_id_selected=m, selection_method=codes.METHOD_MASTER_DATA,
                           flag=codes.SUPPLY_RESOLVED, reason="identifier given by master data")
            else:
                rec["reason"] = "master-data identifier not observed in the exports"
        else:
            rec.update(_cross_profile(g, cands))
        if rec["flag"] == codes.SUPPLY_AMBIGUOUS:
            top = days.sort_index().sort_values(ascending=False, kind="stable")
            rec["suggested_supply_id"] = top.index[0]
            rec["reason"] = (rec["reason"] + "; " if rec["reason"] else "") + (
                f"suggestion only (most days observed: {int(top.iloc[0])}); not evidence")
        records.append(rec)

    table = pd.DataFrame.from_records(records, columns=SUPPLY_TABLE_COLUMNS)
    # report the selected / suggested id as written in the exports (most frequent raw form of the
    # chosen comparison form; ties -> first in sorted order), never the comparison form itself
    obs["raw"] = obs["supply_id_raw"].astype(str).str.strip()
    raw_counts = obs.groupby(["meter_id", "canon", "raw"]).size().rename("n").reset_index()
    raw_counts = raw_counts.sort_values(["meter_id", "canon", "n", "raw"], ascending=[True, True, False, True])
    raw_form = raw_counts.drop_duplicates(["meter_id", "canon"]).set_index(["meter_id", "canon"])["raw"].to_dict()
    for col in ("supply_id_selected", "suggested_supply_id"):
        table[col] = [raw_form.get((m, c), c) if c is not None and c == c else None
                      for m, c in zip(table["meter_id"], table[col])]
    selected = table.set_index("meter_id")["supply_id_selected"]
    new_frames = {}
    for name, df in frames.items():
        f = df.copy()
        f["supply_id_selected"] = f["meter_id"].map(selected).astype("string")
        new_frames[name] = f
    return table, new_frames


def _cross_profile(g: pd.DataFrame, cands: list[str]) -> dict:
    """CROSS_PROFILE rule: the profiles where the meter shows a single identifier all show the
    same one, it is a candidate, and it is observed on dates shared with the ambiguous profile."""
    per_prof = g.groupby("profile")["canon"].unique()
    ambiguous = [p for p, ids in per_prof.items() if len(ids) > 1]
    single = {p: ids[0] for p, ids in per_prof.items() if len(ids) == 1}
    if not single:
        reason = "several identifiers in every profile; no cross-profile evidence"
        amb = g[g["profile"].isin(ambiguous)]
        ranges = amb.groupby("canon")["local_date"].agg(["min", "max"]).sort_values("min")
        if len(ranges) > 1 and (ranges["min"].iloc[1:].to_numpy() > ranges["max"].iloc[:-1].to_numpy()).all():
            reason += "; identifiers observed in disjoint periods (possible supply change)"
        return {"reason": reason}
    agreed = set(single.values())
    if len(agreed) != 1:
        return {"reason": "profiles with a single identifier disagree"}
    chosen = agreed.pop()
    if chosen not in cands:  # pragma: no cover - chosen always comes from g
        return {"reason": "cross-profile identifier not among candidates"}
    dates_single = set(g.loc[g["profile"].isin(single) & (g["canon"] == chosen), "local_date"])
    dates_amb = set(g.loc[g["profile"].isin(ambiguous), "local_date"])
    if not dates_single & dates_amb:
        return {"reason": "cross-profile identifier observed on no shared date"}
    others = sorted(set(cands) - {chosen})
    return {
        "supply_id_selected": chosen,
        "selection_method": codes.METHOD_CROSS_PROFILE,
        "flag": codes.SUPPLY_RESOLVED,
        "reason": (f"only identifier in {', '.join(sorted(single))} for shared dates; "
                   f"alternative(s) {', '.join(others)} absent from those profiles"),
    }
