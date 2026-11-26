"""Physical limits per meter.

Parameters (``meter_params.csv``): ``phases``, ``u_nom_v``, ``i_max_a``, ``p_contracted_kw``,
``register_max_kwh``, keyed by ``key_type`` = ``meter_id`` | ``supply_id`` | ``group``.

Each parameter is resolved **independently** with the precedence
``METER > SUPPLY > GROUP > INFERRED (phases only) > DEFAULT``.
``limits_source`` of a meter is the *weakest* source among the three parameters needed for the
maximum power (phases, nominal voltage, I_max), or ``UNKNOWN`` when one of them is missing;
``limits_detail`` lists the source of every parameter.

    P_max [kW] = phases * U_n * k_U * I_max / 1000

It bounds the apparent power, hence also active and reactive power (|P|, |Q| <= S). Energy
bounds are P_max multiplied by the elapsed hours (0.25 h per 15-minute interval; the real
length of the local day for daily registers).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .rules.register import RegisterLimits
from .schema import ConfigError

SOURCES = ("METER", "SUPPLY", "GROUP", "INFERRED", "DEFAULT")
_RANK = {s: i for i, s in enumerate(SOURCES)}            # lower = stronger
PARAMS = ("phases", "u_nom_v", "i_max_a", "p_contracted_kw", "register_max_kwh")
_KEY_SOURCE = {"meter_id": "METER", "supply_id": "SUPPLY", "group": "GROUP"}


def load_meter_params(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in ("key_type", "key") if c not in df.columns]
    if missing:
        raise ConfigError("CONFIG_INVALID", f"meter_params: missing columns {missing}")
    unknown = sorted(set(df.columns) - {"key_type", "key", *PARAMS})
    if unknown:
        raise ConfigError("CONFIG_INVALID", f"meter_params: unknown columns {unknown}")
    bad_type = sorted(set(df["key_type"].dropna()) - set(_KEY_SOURCE))
    if bad_type or df["key_type"].isna().any():
        raise ConfigError("CONFIG_INVALID", f"meter_params: key_type must be one of {sorted(_KEY_SOURCE)}")
    out = df[["key_type", "key"]].copy()
    out["key"] = out["key"].str.strip().str.upper()
    for p in PARAMS:
        if p not in df.columns:
            out[p] = np.nan
            continue
        num = pd.to_numeric(df[p], errors="coerce")
        if (df[p].notna() & num.isna()).any() or (num <= 0).any():
            raise ConfigError("CONFIG_INVALID", f"meter_params: {p} must be a positive number")
        out[p] = num
    if out["phases"].notna().any() and not out["phases"].dropna().isin([1, 2, 3]).all():
        raise ConfigError("CONFIG_INVALID", "meter_params: phases must be 1, 2 or 3")
    if out.duplicated(["key_type", "key"]).any():
        raise ConfigError("CONFIG_INVALID", "meter_params: duplicated (key_type, key)")
    return out


def load_meter_groups(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if "meter_id" not in df.columns:
        raise ConfigError("CONFIG_INVALID", "meter_groups: missing column meter_id")
    df["meter_id"] = df["meter_id"].str.strip().str.upper()
    if df["meter_id"].duplicated().any():
        raise ConfigError("CONFIG_INVALID", "meter_groups: a meter_id appears twice")
    return df


def infer_polyphase(instrumentation: pd.DataFrame | None) -> set[str]:
    """Meters with any phase-2 or phase-3 voltage reading (evidence of a polyphase meter)."""
    if instrumentation is None:
        return set()
    cols = [c for c in ("voltage_l2", "voltage_l3") if c in instrumentation.columns]
    if not cols:
        return set()
    has = instrumentation[cols].notna().any(axis=1)
    return set(instrumentation.loc[has, "meter_id"])


def resolve_limits(
    meters,
    settings: Settings,
    params: pd.DataFrame | None = None,
    groups: pd.DataFrame | None = None,
    supply_of: dict[str, str] | None = None,
    polyphase: set[str] | None = None,
) -> pd.DataFrame:
    """One row per meter with the resolved parameters, P_max and their sources."""
    meters = sorted(set(meters))
    table = pd.DataFrame({"meter_id": meters})
    params = params if params is not None else pd.DataFrame(columns=["key_type", "key", *PARAMS])
    lookup = {kt: g.set_index("key")[list(PARAMS)].to_dict("index") for kt, g in params.groupby("key_type")}
    group_of = groups.set_index("meter_id")["group"].to_dict() if groups is not None and "group" in groups else {}
    supply_of = {k.upper(): str(v).strip().upper() for k, v in (supply_of or {}).items() if v is not None and v == v}
    infer = settings.defaults.infer_phases_from_instrumentation and polyphase is not None
    defaults = {"phases": settings.defaults.phases, "u_nom_v": settings.nominal_voltage_v,
                "i_max_a": settings.defaults.i_max_a}

    values = {p: [] for p in PARAMS}
    sources = {p: [] for p in PARAMS}
    for m in meters:
        keys = {"meter_id": m, "supply_id": supply_of.get(m), "group": group_of.get(m)}
        for p in PARAMS:
            val, src = np.nan, None
            for kt in ("meter_id", "supply_id", "group"):
                k = keys[kt]
                if k is None or kt not in lookup or k.upper() not in lookup[kt]:
                    continue
                v = lookup[kt][k.upper()][p]
                if pd.notna(v):
                    val, src = float(v), _KEY_SOURCE[kt]
                    break
            if src is None and p == "phases" and infer and m in polyphase:
                val, src = 3.0, "INFERRED"
            if src is None and defaults.get(p) is not None:
                val, src = float(defaults[p]), "DEFAULT"
            values[p].append(val)
            sources[p].append(src)
    for p in PARAMS:
        table[p] = values[p]
    k_u = settings.defaults.overvoltage_factor
    table["p_max_kw"] = table["phases"] * table["u_nom_v"] * k_u * table["i_max_a"] / 1000

    detail, overall = [], []
    for i in range(len(table)):
        srcs = {p: sources[p][i] for p in PARAMS}
        detail.append(",".join(f"{p}={srcs[p] or 'NONE'}" for p in PARAMS))
        needed = [srcs[p] for p in ("phases", "u_nom_v", "i_max_a")]
        overall.append("UNKNOWN" if None in needed else max(needed, key=_RANK.get))
    table["limits_source"] = overall
    table["limits_detail"] = detail
    return table


def to_register_limits(limits: pd.DataFrame, settings: Settings) -> RegisterLimits:
    """Register-rule limits. Meters with UNKNOWN limits get the absolute ceiling as P_max, so
    only increments that are absurd for any low-voltage installation become REGISTER_JUMP."""
    p = limits.set_index("meter_id")["p_max_kw"].fillna(settings.absolute_max_kw)
    reg_max = limits.set_index("meter_id")["register_max_kwh"].dropna()
    return RegisterLimits(p_max_kw=p.to_dict(), register_max_kwh=reg_max.to_dict())
