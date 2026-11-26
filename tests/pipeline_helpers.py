"""Chain stages 2-5 for tests. Synthetic data only."""

from __future__ import annotations

import pandas as pd

from ami_dq.config import Settings
from ami_dq.coverage import classify_days, meter_days
from ami_dq.dedup import deduplicate
from ami_dq.limits import resolve_limits, to_register_limits
from ami_dq.rules.register import process_registers
from ami_dq.rules.variable import apply_variable_rules, derive_register_total, register_prechecks
from ami_dq.schema import Profile, ProfileSchema
from ami_dq.timegrid import assign_time
from ami_dq.variables import init_variables

INTERVAL = ProfileSchema(Profile.INTERVAL, "%d/%m/%Y %H:%M", step_minutes=15,
                         columns={c: c for c in ("meter_id", "ts", "kwh_import")})
REGISTER = ProfileSchema(Profile.REGISTER, "%d/%m/%Y", columns={c: c for c in ("meter_id", "ts", "kwh_total")})
INSTR = ProfileSchema(Profile.INSTRUMENTATION, "%d/%m/%Y %H:%M", step_minutes=60,
                      columns={c: c for c in ("meter_id", "ts", "current_l1", "relay_state")})

KPI_VAR = {Profile.INTERVAL: "kwh_import", Profile.REGISTER: "kwh_total", Profile.INSTRUMENTATION: "current_l1"}


def ts(day: str, slot: int, step: int = 15) -> str:
    m = slot * step
    return f"{day} {m // 60:02d}:{m % 60:02d}"


def day_rows(meter: str, day: str, slots, value="0.1", step=15, var="kwh_import", **extra):
    return [dict(meter_id=meter, ts=ts(day, s, step), **{var: value}, **extra) for s in slots]


def frame_from(records, schema: ProfileSchema, settings: Settings | None = None, params=None, lp1_daily=None):
    settings = settings or Settings()
    df = pd.DataFrame(records)
    for c in schema.measured:
        if c not in df.columns:
            df[c] = None
        df[c] = df[c].map(lambda x: None if x is None or (isinstance(x, float) and pd.isna(x)) else str(x))
    df.insert(0, "src_row", range(1, len(df) + 1))
    df.insert(0, "src_file", "synthetic.csv")
    f = init_variables(deduplicate(assign_time(df, schema, settings.timezone), schema).frame, schema)
    limits = resolve_limits(f["meter_id"].dropna().unique(), settings, params)
    if schema.profile is Profile.REGISTER:
        f, _ = register_prechecks(f, settings, limits)
        f = derive_register_total(f)
    f = process_registers(f, schema, settings.timezone, settings.registers,
                          to_register_limits(limits, settings), lp1_daily).frame
    f, _ = apply_variable_rules(f, schema, settings, limits)
    return f


def coverage(frame, schema: ProfileSchema, settings: Settings | None = None, roster=None, days=None, manifest=None):
    settings = settings or Settings()
    md = meter_days(frame, KPI_VAR[schema.profile], settings.timezone, schema.step_minutes, roster, days)
    return md, classify_days(md, frame, settings.coverage, manifest)
