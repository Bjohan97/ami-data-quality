"""Installation settings (``installation.toml``), validated at start-up.

Every threshold lives here so that users can adapt the tool without touching the code.
Unknown keys are rejected (a typo must not silently fall back to a default).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .rules.register import RegisterConfig
from .schema import ConfigError
from .timegrid import check_timezone


@dataclass(frozen=True)
class InstallationDefaults:
    phases: int | None = None          # None -> physical limits UNKNOWN unless meter_params gives them
    i_max_a: float | None = None
    overvoltage_factor: float = 1.10
    current_hard_factor: float = 1.5
    contracted_margin: float = 0.10
    infer_phases_from_instrumentation: bool = False


@dataclass(frozen=True)
class QualitySettings:
    voltage_hard_factor: float = 1.36          # 300 V with 220 V nominal
    voltage_band: float = 0.10                 # +/-10 % quality band (warning only)
    frequency_hard_hz: float = 5.0             # f_n +/- 5 Hz -> invalid outside
    frequency_band_hz: float = 1.0             # f_n +/- 1 Hz -> warning outside
    tariff_tol_kwh: float = 0.01
    stat_outlier_k: float = 10.0               # median + k * 1.4826 * MAD (UNKNOWN limits only)
    # Exact values that encode "no data" (0xFFFF-style). Applied to interval and instantaneous
    # variables only: cumulative registers legitimately exceed 65 535 kWh, so they get no generic
    # code unless the user lists one in register_sentinels.
    sentinels: tuple[float, ...] = (65535.0,)
    frequency_sentinels: tuple[float, ...] = (655.35,)
    register_sentinels: tuple[float, ...] = ()


@dataclass(frozen=True)
class RelaySettings:
    open_voltage_code_v: float = 1000.0
    open_current_tol_a: float = 0.1
    open_state_value: str = "0"


@dataclass(frozen=True)
class CoverageSettings:
    border_share_last_min: float = 0.95
    border_density_min: float = 0.95
    border_prev_day_cov_min: float = 0.90
    border_suspected_cov_max: float = 0.90
    fleet_low_coverage_max: float = 0.50


@dataclass(frozen=True)
class KpiSettings:
    interval_profile_variable: str = "kwh_import"
    register_profile_variable: str = "kwh_total"
    instrumentation_profile_variable: str = "current_l1"
    legacy_series_prefix: str = ""


@dataclass(frozen=True)
class ReconciliationSettings:
    rel_tol: float = 0.02
    abs_tol_kwh: float = 0.05
    separation_factor: float = 2.0


@dataclass(frozen=True)
class Settings:
    timezone: str = "America/Lima"
    nominal_voltage_v: float = 220.0
    nominal_frequency_hz: float = 60.0
    absolute_max_kw: float = 1000.0
    output_utc: bool = False
    defaults: InstallationDefaults = field(default_factory=InstallationDefaults)
    quality: QualitySettings = field(default_factory=QualitySettings)
    relay: RelaySettings = field(default_factory=RelaySettings)
    registers: RegisterConfig = field(default_factory=RegisterConfig)
    coverage: CoverageSettings = field(default_factory=CoverageSettings)
    kpi: KpiSettings = field(default_factory=KpiSettings)
    reconciliation: ReconciliationSettings = field(default_factory=ReconciliationSettings)


_SECTIONS = ("defaults", "quality", "relay", "registers", "coverage", "kpi", "reconciliation")


def _build(cls, raw: dict, section: str):
    allowed = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ConfigError("CONFIG_INVALID", f"[{section}] unknown keys: {unknown}")
    kwargs = {}
    for k, v in raw.items():
        if isinstance(v, list):
            v = tuple(v)
        kwargs[k] = v
    return cls(**kwargs)


def _positive(name: str, value, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ConfigError("CONFIG_INVALID", f"{name} must be a positive number, got {value!r}")


def validate(s: Settings) -> Settings:
    check_timezone(s.timezone)
    for name in ("nominal_voltage_v", "nominal_frequency_hz", "absolute_max_kw"):
        _positive(name, getattr(s, name))
    d = s.defaults
    if d.phases is not None and d.phases not in (1, 2, 3):
        raise ConfigError("CONFIG_INVALID", f"defaults.phases must be 1, 2 or 3, got {d.phases!r}")
    _positive("defaults.i_max_a", d.i_max_a, allow_none=True)
    for name in ("overvoltage_factor", "current_hard_factor"):
        _positive(f"defaults.{name}", getattr(d, name))
    if d.contracted_margin < 0:
        raise ConfigError("CONFIG_INVALID", "defaults.contracted_margin must be >= 0")
    q = s.quality
    for name in ("voltage_hard_factor", "voltage_band", "frequency_hard_hz", "frequency_band_hz",
                 "tariff_tol_kwh", "stat_outlier_k"):
        _positive(f"quality.{name}", getattr(q, name))
    r = s.registers
    for name in ("tolerance_kwh", "reset_floor_kwh", "max_neighbor_gap_days", "rel_tol", "abs_tol_kwh",
                 "separation_factor"):
        _positive(f"registers.{name}", getattr(r, name))
    c = s.coverage
    for name in ("border_share_last_min", "border_density_min", "border_prev_day_cov_min",
                 "border_suspected_cov_max", "fleet_low_coverage_max"):
        v = getattr(c, name)
        if not isinstance(v, (int, float)) or not 0 < v <= 1:
            raise ConfigError("CONFIG_INVALID", f"coverage.{name} must be in (0, 1], got {v!r}")
    for name in ("rel_tol", "abs_tol_kwh", "separation_factor"):
        _positive(f"reconciliation.{name}", getattr(s.reconciliation, name))
    return s


def load_installation(path: str | Path) -> Settings:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    known = {"installation", *_SECTIONS}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError("CONFIG_INVALID", f"unknown sections: {unknown}")
    inst = dict(raw.get("installation", {}))
    top = {f.name for f in fields(Settings)} - set(_SECTIONS)
    bad = sorted(set(inst) - top)
    if bad:
        raise ConfigError("CONFIG_INVALID", f"[installation] unknown keys: {bad}")
    regs = dict(raw.get("registers", {}))
    rec = raw.get("reconciliation", {})
    # the reconciliation tolerances are shared with the register conflict evidence
    for k in ("rel_tol", "abs_tol_kwh", "separation_factor"):
        if k in rec:
            regs.setdefault(k, rec[k])
    s = Settings(
        **inst,
        defaults=_build(InstallationDefaults, raw.get("defaults", {}), "defaults"),
        quality=_build(QualitySettings, raw.get("quality", {}), "quality"),
        relay=_build(RelaySettings, {k: (str(v) if k == "open_state_value" else v)
                                     for k, v in raw.get("relay", {}).items()}, "relay"),
        registers=_build(RegisterConfig, regs, "registers"),
        coverage=_build(CoverageSettings, raw.get("coverage", {}), "coverage"),
        kpi=_build(KpiSettings, raw.get("kpi", {}), "kpi"),
        reconciliation=_build(ReconciliationSettings, rec, "reconciliation"),
    )
    return validate(s)
