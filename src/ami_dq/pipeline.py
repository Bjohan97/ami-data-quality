"""End-to-end processing of one batch of exports (stages 1-12 in order).

Order matters and is fixed here:
    read -> map columns -> time grid -> [series filter] -> duplicates -> variables
    -> limits -> (register profile: single-row checks, derived total) -> registers & conflicts
    -> per-variable rules -> supply resolution -> coverage -> day classes -> KPI
The interval profile is processed first so that its daily energy can serve as evidence for
register conflicts and for the interval/register reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import Settings
from .coverage import Manifest, classify_days, meter_days
from .dedup import deduplicate, resolve_supply
from .io import read_export
from .kpi import kpi_new
from .limits import infer_polyphase, resolve_limits, to_register_limits
from .reconcile import interval_daily, reconcile
from .rules.register import process_registers
from .rules.row import filter_series_prefix
from .rules.variable import apply_variable_rules, derive_register_total, register_prechecks
from .schema import Profile, ProfileSchema, apply_schema
from .timegrid import Window, assign_time
from .variables import init_variables

ORDER = (Profile.INTERVAL, Profile.INSTRUMENTATION, Profile.REGISTER)


@dataclass
class ProfileResult:
    frame: pd.DataFrame
    duplicates: pd.DataFrame
    segments: pd.DataFrame
    conflicts: pd.DataFrame
    issues: pd.DataFrame
    limits: pd.DataFrame
    meter_days: pd.DataFrame
    days: pd.DataFrame
    kpi: pd.DataFrame


@dataclass
class BatchResult:
    profiles: dict[Profile, ProfileResult] = field(default_factory=dict)
    supply_resolution: pd.DataFrame | None = None
    reconciliation: pd.DataFrame | None = None


def kpi_variable(settings: Settings, profile: Profile) -> str:
    return {Profile.INTERVAL: settings.kpi.interval_profile_variable,
            Profile.REGISTER: settings.kpi.register_profile_variable,
            Profile.INSTRUMENTATION: settings.kpi.instrumentation_profile_variable}[profile]


_REGISTER_RULES = ("REGISTER_RESET", "REGISTER_DECREASE", "REGISTER_SPIKE", "REGISTER_ROLLBACK",
                   "REGISTER_ROLLOVER", "REGISTER_JUMP")


def _register_issues(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Issue rows for the register-segmentation decisions (they live in v_reasons)."""
    from .rules.variable import ISSUE_COLUMNS

    rows = []
    for col in [c for c in frame.columns if c.endswith("_reasons") and c != "row_reasons"]:
        var = col[: -len("_reasons")]
        reasons = frame[col].fillna("")
        for rule in _REGISTER_RULES:
            hit = reasons.str.contains(rule, regex=False)
            if hit.any():
                h = frame[hit]
                rows.append(pd.DataFrame({
                    "src_file": h["src_file"], "src_row": h["src_row"], "meter_id": h["meter_id"], "variable": var,
                    "rule_id": rule, "scope": "SERIES", "observed": h[f"{var}_raw"].astype("string"),
                    "bounds": "neighbouring readings of the same register", "limits_source": h.get("limits_source"),
                    "result_q": h[f"{var}_q"]}))
    return pd.concat(rows, ignore_index=True)[ISSUE_COLUMNS] if rows else None


def load_profile(paths, schema: ProfileSchema, settings: Settings, window: Window | None = None,
                 series_prefix: str = "") -> pd.DataFrame:
    """Read one or more files of a profile and place them on the time grid."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    frames = [apply_schema(read_export(p, sep=schema.separator), schema) for p in paths]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    df = assign_time(df, schema, settings.timezone, window)
    return filter_series_prefix(df, series_prefix)


def process_profile(df: pd.DataFrame, schema: ProfileSchema, settings: Settings,
                    meter_params: pd.DataFrame | None = None, groups: pd.DataFrame | None = None,
                    supply_of: dict | None = None, polyphase: set | None = None,
                    lp1_daily: pd.DataFrame | None = None, manifest: Manifest | None = None,
                    group_col: str | None = None) -> ProfileResult:
    tz = settings.timezone
    dd = deduplicate(df, schema)
    f = init_variables(dd.frame, schema)
    limits = resolve_limits(f["meter_id"].dropna().unique(), settings, meter_params, groups, supply_of, polyphase)
    pre_issues = None
    if schema.profile is Profile.REGISTER:
        f, pre_issues = register_prechecks(f, settings, limits)
        f = derive_register_total(f)
    reg = process_registers(f, schema, tz, settings.registers, to_register_limits(limits, settings), lp1_daily)
    f, issues = apply_variable_rules(reg.frame, schema, settings, limits)
    parts = [x for x in (pre_issues, _register_issues(f), issues) if x is not None and len(x)]
    issues = pd.concat(parts, ignore_index=True) if parts else issues
    var = kpi_variable(settings, schema.profile)
    md = meter_days(f, var, tz, schema.step_minutes)
    days = classify_days(md, f, settings.coverage, manifest)
    kpi = kpi_new(md, days, groups, group_col)
    return ProfileResult(f, dd.duplicates, reg.segments, reg.conflicts, issues, limits, md, days, kpi)


def process_batch(files: dict[Profile, object], schemas: dict[Profile, ProfileSchema], settings: Settings,
                  meter_params: pd.DataFrame | None = None, groups: pd.DataFrame | None = None,
                  master_supply: dict | None = None, window: Window | None = None,
                  manifest: Manifest | None = None, group_col: str | None = None,
                  series_prefix: str = "") -> BatchResult:
    """Process every available profile; the interval profile first (evidence for registers)."""
    out = BatchResult()
    loaded = {p: load_profile(files[p], schemas[p], settings, window, series_prefix) for p in ORDER if p in files}
    polyphase = None
    if Profile.INSTRUMENTATION in loaded and settings.defaults.infer_phases_from_instrumentation:
        tmp = init_variables(loaded[Profile.INSTRUMENTATION], schemas[Profile.INSTRUMENTATION])
        polyphase = infer_polyphase(tmp)
    # supply ids are resolved on the de-duplicated frames of every profile
    dedup_frames = {p.value: deduplicate(d, schemas[p]).frame for p, d in loaded.items()}
    supply_table, _ = resolve_supply(dedup_frames, master_supply)
    supply_of = supply_table.set_index("meter_id")["supply_id_selected"].dropna().to_dict() if len(supply_table) else {}
    out.supply_resolution = supply_table
    lp1_daily = None
    for p in ORDER:
        if p not in loaded:
            continue
        res = process_profile(loaded[p], schemas[p], settings, meter_params, groups, supply_of, polyphase,
                              lp1_daily if p is Profile.REGISTER else None, manifest, group_col)
        res.frame["supply_id_selected"] = res.frame["meter_id"].map(supply_of).astype("string")
        if p is Profile.INTERVAL:
            lp1_daily = interval_daily(res.frame, res.meter_days, settings.kpi.interval_profile_variable)
        if p is Profile.REGISTER and lp1_daily is not None:
            res.frame, out.reconciliation = reconcile(res.frame, lp1_daily, settings.reconciliation,
                                                      settings.kpi.register_profile_variable)
        out.profiles[p] = res
    return out
