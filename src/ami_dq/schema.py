"""Column mapping from export files to canonical names.

The column names of a real export are configuration (``column_map.toml``), never code. This
module validates the mapping and renames the columns of a DataFrame read by ``ami_dq.io``.

Profiles
--------
``interval_profile``         15-minute load profile, interval-beginning timestamps
``register_profile``         daily cumulative energy registers, read at 00:00 of the date
``instrumentation_profile``  hourly instantaneous values (V, I, f, PF, relay state)
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd


class ConfigError(ValueError):
    """Invalid or incomplete configuration. ``code`` is a stable machine-readable tag."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class Profile(str, Enum):
    INTERVAL = "interval_profile"
    REGISTER = "register_profile"
    INSTRUMENTATION = "instrumentation_profile"


# Default grid step in minutes (None = one reading per local calendar day).
DEFAULT_STEP_MINUTES: dict[Profile, int | None] = {
    Profile.INTERVAL: 15,
    Profile.REGISTER: None,
    Profile.INSTRUMENTATION: 60,
}

IDENTITY_COLUMNS = ("meter_id", "supply_id", "ts", "status")
REQUIRED_COLUMNS = ("meter_id", "ts")

MEASURED_COLUMNS: dict[Profile, tuple[str, ...]] = {
    Profile.INTERVAL: ("kwh_import", "kwh_export", "kvarh_q1", "kvarh_q2", "kvarh_q3", "kvarh_q4"),
    Profile.REGISTER: ("kwh_total", "kwh_t1", "kwh_t2", "kwh_t3", "kvarh_pos", "kvarh_neg"),
    Profile.INSTRUMENTATION: (
        "current_l1", "current_l2", "current_l3",
        "voltage_l1", "voltage_l2", "voltage_l3",
        "frequency", "pf_a", "pf_b", "relay_state",
    ),
}

PROVENANCE_COLUMNS = ("src_file", "src_row")


@dataclass(frozen=True)
class ProfileSchema:
    profile: Profile
    date_format: str
    separator: str = ";"
    step_minutes: int | None = None
    columns: dict[str, str] = field(default_factory=dict)  # canonical -> source

    @property
    def measured(self) -> tuple[str, ...]:
        return tuple(c for c in MEASURED_COLUMNS[self.profile] if c in self.columns)


def _schema_from_dict(name: str, raw: dict) -> ProfileSchema:
    try:
        profile = Profile(name)
    except ValueError:
        raise ConfigError("CONFIG_UNKNOWN_PROFILE", f"unknown profile section [{name}]") from None
    if "date_format" not in raw:
        raise ConfigError("CONFIG_INVALID", f"[{name}] needs date_format")
    cols = raw.get("columns", {})
    if not isinstance(cols, dict):
        raise ConfigError("CONFIG_INVALID", f"[{name}.columns] must be a table")
    allowed = set(IDENTITY_COLUMNS) | set(MEASURED_COLUMNS[profile])
    unknown = sorted(set(cols) - allowed)
    if unknown:
        raise ConfigError("CONFIG_INVALID", f"[{name}.columns] unknown canonical names: {unknown}")
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        raise ConfigError("CONFIG_INVALID", f"[{name}.columns] must map {missing}")
    if not any(c in cols for c in MEASURED_COLUMNS[profile]):
        raise ConfigError("CONFIG_INVALID", f"[{name}.columns] maps no measured variable")
    sources = list(cols.values())
    if len(set(sources)) != len(sources):
        raise ConfigError("CONFIG_INVALID", f"[{name}.columns] a source column is mapped twice")
    step = raw.get("step_minutes", DEFAULT_STEP_MINUTES[profile])
    if profile is Profile.REGISTER:
        step = None
    elif not isinstance(step, int) or step <= 0 or 1440 % step:
        raise ConfigError("CONFIG_INVALID", f"[{name}] step_minutes must divide 1440, got {step!r}")
    return ProfileSchema(
        profile=profile,
        date_format=str(raw["date_format"]),
        separator=str(raw.get("separator", ";")),
        step_minutes=step,
        columns={str(k): str(v) for k, v in cols.items()},
    )


def load_column_map(path: str | Path) -> dict[Profile, ProfileSchema]:
    """Load and validate a ``column_map.toml`` file."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return {s.profile: s for s in (_schema_from_dict(k, v) for k, v in raw.items())}


def apply_schema(df: pd.DataFrame, schema: ProfileSchema) -> pd.DataFrame:
    """Rename mapped source columns to canonical names and keep only those plus provenance.

    * every mapped source column must exist (``CONFIG_MISSING_COLUMN`` otherwise);
    * ``meter_id`` is normalised (stripped, upper-case); ``supply_id`` is kept exactly as read;
    * unmapped source columns are dropped and listed in ``attrs["unmapped_columns"]``.
    """
    missing = [src for src in schema.columns.values() if src not in df.columns]
    if missing:
        raise ConfigError("CONFIG_MISSING_COLUMN", f"{schema.profile.value}: columns not in file: {missing}")
    rename = {src: canon for canon, src in schema.columns.items()}
    keep = [c for c in PROVENANCE_COLUMNS if c in df.columns] + list(rename)
    out = df[keep].rename(columns=rename).copy()
    out["meter_id"] = out["meter_id"].str.strip().str.upper()
    if "supply_id" in out.columns:
        out = out.rename(columns={"supply_id": "supply_id_raw"})
    out.attrs = dict(df.attrs)
    out.attrs["profile"] = schema.profile.value
    out.attrs["unmapped_columns"] = [c for c in df.columns if c not in rename and c not in PROVENANCE_COLUMNS]
    return out
