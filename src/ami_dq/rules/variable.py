"""Per-variable and cross-variable rules (stage 8 of the design).

Each rule touches only the variables it is about: an invalid voltage does not invalidate the
current or the energy of the same row. Every rule that fires is recorded in the long-format
``issues`` table with the observed value, the bounds used and where the limits came from.

Severity policy
---------------
INVALID             physically impossible with known parameters, an encoded value, or evidence
SUSPECT             inconsistent, but it is unknown which value is wrong
VALID_WITH_WARNING  possible but unusual (quality bands, contracted power, statistical outlier)

INVALID values are emptied in ``v`` (``v_raw`` keeps the text); SUSPECT values are kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import codes
from ..config import Settings
from ..schema import MEASURED_COLUMNS, Profile, ProfileSchema
from ..variables import USABLE, set_quality
from .register import _midnight_hours

ISSUE_COLUMNS = ["src_file", "src_row", "meter_id", "variable", "rule_id", "scope", "observed", "bounds",
                 "limits_source", "result_q"]

ENERGY_INTERVAL = ("kwh_import", "kwh_export", "kvarh_q1", "kvarh_q2", "kvarh_q3", "kvarh_q4")
ACTIVE_INTERVAL = ("kwh_import", "kwh_export")
VOLTAGES = ("voltage_l1", "voltage_l2", "voltage_l3")
CURRENTS = ("current_l1", "current_l2", "current_l3")
POWER_FACTORS = ("pf_a", "pf_b")

# rule codes
SENTINEL_FFFF = "SENTINEL_FFFF"
NEGATIVE_ENERGY = "NEGATIVE_ENERGY"
ENERGY_INTERVAL_OUT_OF_RANGE = "ENERGY_INTERVAL_OUT_OF_RANGE"
ABSOLUTE_CEILING = "ABSOLUTE_CEILING"
CONTRACTED_POWER_EXCEEDED = "CONTRACTED_POWER_EXCEEDED"
STAT_OUTLIER = "STAT_OUTLIER"
TARIFF_SUM_MISMATCH = "TARIFF_SUM_MISMATCH"
TOTAL_DERIVED = "TOTAL_DERIVED"
RELAY_OPEN_CODE = "RELAY_OPEN_CODE"
RELAY_OPEN_CURRENT_INCONSISTENT = "RELAY_OPEN_CURRENT_INCONSISTENT"
VOLTAGE_OUT_OF_RANGE = "VOLTAGE_OUT_OF_RANGE"
VOLTAGE_ZERO = "VOLTAGE_ZERO"
VOLTAGE_QUALITY_BAND = "VOLTAGE_QUALITY_BAND"
FREQ_OUT_OF_RANGE = "FREQ_OUT_OF_RANGE"
FREQ_QUALITY_BAND = "FREQ_QUALITY_BAND"
CURRENT_OUT_OF_RANGE = "CURRENT_OUT_OF_RANGE"
CURRENT_ABOVE_IMAX = "CURRENT_ABOVE_IMAX"
PF_OUT_OF_RANGE = "PF_OUT_OF_RANGE"

EPS = 1e-9


class _Rules:
    def __init__(self, df: pd.DataFrame, limits: pd.DataFrame | None, settings: Settings):
        self.df = df
        self.s = settings
        self.issues: list[pd.DataFrame] = []
        self.live = df["row_status"] != codes.REJECTED
        lim = limits.set_index("meter_id") if limits is not None and len(limits) else None

        def per_meter(col, default=np.nan):
            if lim is None or col not in lim.columns:
                return pd.Series(default, index=df.index, dtype=object if isinstance(default, str) else float)
            return df["meter_id"].map(lim[col]).fillna(default)

        self.p_max = per_meter("p_max_kw").astype(float)
        self.p_c = per_meter("p_contracted_kw").astype(float)
        self.i_max = per_meter("i_max_a").astype(float)
        self.u_nom = per_meter("u_nom_v", settings.nominal_voltage_v).astype(float)
        self.source = per_meter("limits_source", "UNKNOWN").astype(str)
        df["limits_source"] = self.source

    # --- helpers -----------------------------------------------------------------------
    def usable(self, var: str) -> pd.Series:
        return self.live & self.df[f"{var}_q"].isin(USABLE)

    def fire(self, mask: pd.Series, var: str, quality: str, rule: str, scope: str = "VARIABLE",
             bounds="") -> None:
        mask = mask.fillna(False) & self.live
        idx = mask[mask].index
        if len(idx) == 0:
            return
        observed = self.df.loc[idx, f"{var}_raw"].astype("string")
        b = bounds.loc[idx].map(lambda x: format(float(x), ".6g")) if isinstance(bounds, pd.Series) else bounds
        self.issues.append(pd.DataFrame({
            "src_file": self.df.loc[idx, "src_file"], "src_row": self.df.loc[idx, "src_row"],
            "meter_id": self.df.loc[idx, "meter_id"], "variable": var, "rule_id": rule, "scope": scope,
            "observed": observed, "bounds": b, "limits_source": self.source.loc[idx], "result_q": quality,
        }))
        set_quality(self.df, idx, var, quality, rule, clear_value=(quality == codes.INVALID))

    def present(self, cols) -> list[str]:
        return [c for c in cols if c in self.df.columns]

    def stat_outlier(self, var: str, series: pd.Series, mask_base: pd.Series) -> None:
        """Robust per-meter outlier on ``series`` (only meters with UNKNOWN limits). Warning only."""
        m = mask_base & (self.source == "UNKNOWN") & series.notna()
        if not m.any():
            return
        v = series[m]
        meter = self.df.loc[m, "meter_id"]
        med = v.groupby(meter).transform("median")
        mad = (v - med).abs().groupby(meter).transform("median")
        thr = med + self.s.quality.stat_outlier_k * 1.4826 * mad
        hit = (mad > 0) & (v > thr)
        full = pd.Series(False, index=self.df.index)
        full[hit[hit].index] = True
        self.fire(full, var, codes.VALID_WITH_WARNING, STAT_OUTLIER, bounds=thr.reindex(self.df.index))

    # --- common -------------------------------------------------------------------------
    def sentinels(self, cols, values) -> None:
        if not values:
            return
        for v in self.present(cols):
            hit = pd.Series(False, index=self.df.index)
            for code_v in values:
                hit |= np.isclose(self.df[v], code_v)
            self.fire(self.usable(v) & hit, v, codes.INVALID, SENTINEL_FFFF,
                      bounds=f"codes {[float(x) for x in values]}")

    def not_supported(self, cols) -> None:
        for v in self.present(cols):
            null = self.df[f"{v}_q"] == codes.NULL
            all_null = (null | ~self.live).groupby(self.df["meter_id"]).transform("all")
            idx = (self.live & all_null & null)
            set_quality(self.df, idx[idx].index, v, codes.NOT_SUPPORTED, codes.NOT_SUPPORTED, force=True)

    # --- interval profile ------------------------------------------------------------------
    def interval(self, step_minutes: int) -> None:
        df, dt_h = self.df, step_minutes / 60
        cols = self.present(ENERGY_INTERVAL)
        self.sentinels(cols, self.s.quality.sentinels)
        for v in cols:
            self.fire(self.usable(v) & (df[v] < 0), v, codes.INVALID, NEGATIVE_ENERGY, bounds=">= 0")
            bound = self.p_max * dt_h
            self.fire(self.usable(v) & (df[v] > bound + EPS), v, codes.INVALID, ENERGY_INTERVAL_OUT_OF_RANGE,
                      bounds=bound)
            ceiling = self.s.absolute_max_kw * dt_h
            self.fire(self.usable(v) & (df[v] > ceiling + EPS), v, codes.INVALID, ABSOLUTE_CEILING,
                      bounds=f"<= {ceiling:g}")
            if v in ACTIVE_INTERVAL:
                cbound = self.p_c * (1 + self.s.defaults.contracted_margin) * dt_h
                self.fire(self.usable(v) & (df[v] > cbound + EPS), v, codes.VALID_WITH_WARNING,
                          CONTRACTED_POWER_EXCEEDED, bounds=cbound)
            self.stat_outlier(v, df[v], self.usable(v))
        self.not_supported(cols)

    # --- register profile ------------------------------------------------------------------
    def register_single_row(self) -> None:
        """Single-reading checks; they must run BEFORE segmentation so that an encoded or
        negative reading never becomes a point (or an anchor) of a register series."""
        df = self.df
        cols = self.present(MEASURED_COLUMNS[Profile.REGISTER])
        self.sentinels(cols, self.s.quality.register_sentinels)
        for v in cols:
            self.fire(self.usable(v) & (df[v] < 0), v, codes.INVALID, NEGATIVE_ENERGY, bounds=">= 0")

    def register(self) -> None:
        df = self.df
        cols = self.present(MEASURED_COLUMNS[Profile.REGISTER])
        self.register_single_row()          # idempotent if register_prechecks already ran
        tariffs = self.present(("kwh_t1", "kwh_t2", "kwh_t3"))
        if "kwh_total" in df.columns and len(tariffs) == 3:
            ok = self.usable("kwh_total") & self.usable("kwh_t1") & self.usable("kwh_t2") & self.usable("kwh_t3")
            mismatch = ok & ((df["kwh_total"] - df[tariffs].sum(axis=1)).abs() > self.s.quality.tariff_tol_kwh)
            for v in ("kwh_total", *tariffs):
                self.fire(mismatch, v, codes.VALID_WITH_WARNING, TARIFF_SUM_MISMATCH, scope="CROSS",
                          bounds=f"|total - (t1+t2+t3)| <= {self.s.quality.tariff_tol_kwh:g}")
        # increments between consecutive usable readings of the same segment
        for v in self.present(("kwh_total",)):
            base = self.usable(v)
            seg_col = f"{v}_segment"
            sub = df.loc[base, ["meter_id", "local_date", v]].copy()
            if sub.empty:
                continue
            sub["seg"] = df.loc[base, seg_col] if seg_col in df.columns else 0
            sub = sub.sort_values(["meter_id", "local_date"], kind="stable")
            sub["h"] = _midnight_hours(sub["local_date"], self.s.timezone)
            g = sub.groupby(["meter_id", "seg"], sort=False)
            rate = (g[v].diff() / g["h"].diff()).reindex(df.index)          # kW
            cbound = self.p_c * (1 + self.s.defaults.contracted_margin)
            self.fire(base & (rate > cbound + EPS), v, codes.VALID_WITH_WARNING, CONTRACTED_POWER_EXCEEDED,
                      bounds=cbound)
            self.stat_outlier(v, rate * 24, base)                              # kWh per 24 h
        self.not_supported(cols)

    # --- instrumentation profile -----------------------------------------------------------
    def instrumentation(self) -> None:
        df, q, r = self.df, self.s.quality, self.s.relay
        relay_open = pd.Series(False, index=df.index)
        if "relay_state" in df.columns:
            relay_open = df["relay_state_raw"].astype("string").str.strip() == r.open_state_value
        self.sentinels(self.present((*VOLTAGES, *CURRENTS, *POWER_FACTORS, "frequency")), q.sentinels)

        for v in self.present(VOLTAGES):
            code = relay_open & np.isclose(df[v], r.open_voltage_code_v)
            self.fire(self.usable(v) & code, v, codes.INVALID, RELAY_OPEN_CODE, scope="CROSS",
                      bounds=f"{r.open_voltage_code_v:g} with relay open")
            hard = self.u_nom * q.voltage_hard_factor
            self.fire(self.usable(v) & ((df[v] < 0) | (df[v] > hard + EPS)), v, codes.INVALID,
                      VOLTAGE_OUT_OF_RANGE, bounds=hard)
            self.fire(self.usable(v) & (df[v] == 0), v, codes.VALID_WITH_WARNING, VOLTAGE_ZERO, bounds="> 0")
            band = (df[v] - self.u_nom).abs() > q.voltage_band * self.u_nom + EPS
            self.fire(self.usable(v) & (df[v] > 0) & band, v, codes.VALID_WITH_WARNING, VOLTAGE_QUALITY_BAND,
                      bounds=self.u_nom * (1 + q.voltage_band))

        if "frequency" in df.columns:
            fn = self.s.nominal_frequency_hz
            f = df["frequency"]
            listed = pd.Series(False, index=df.index)
            for code_v in q.frequency_sentinels:
                listed |= np.isclose(f, code_v)
            self.fire(self.usable("frequency") & listed, "frequency", codes.INVALID, SENTINEL_FFFF,
                      bounds=f"listed codes {list(q.frequency_sentinels)}")
            self.fire(self.usable("frequency") & ((f - fn).abs() > q.frequency_hard_hz + EPS), "frequency",
                      codes.INVALID, FREQ_OUT_OF_RANGE, bounds=f"{fn:g} +/- {q.frequency_hard_hz:g}")
            self.fire(self.usable("frequency") & ((f - fn).abs() > q.frequency_band_hz + EPS), "frequency",
                      codes.VALID_WITH_WARNING, FREQ_QUALITY_BAND, bounds=f"{fn:g} +/- {q.frequency_band_hz:g}")

        for v in self.present(CURRENTS):
            hard = self.i_max * self.s.defaults.current_hard_factor
            self.fire(self.usable(v) & ((df[v] < 0) | (df[v] > hard + EPS)), v, codes.INVALID,
                      CURRENT_OUT_OF_RANGE, bounds=hard)
            self.fire(self.usable(v) & (df[v] > self.i_max + EPS), v, codes.VALID_WITH_WARNING,
                      CURRENT_ABOVE_IMAX, bounds=self.i_max)
            self.fire(self.usable(v) & relay_open & (df[v] > r.open_current_tol_a), v, codes.SUSPECT,
                      RELAY_OPEN_CURRENT_INCONSISTENT, scope="CROSS",
                      bounds=f"<= {r.open_current_tol_a:g} with relay open")

        for v in self.present(POWER_FACTORS):
            self.fire(self.usable(v) & ((df[v] < 0) | (df[v] > 1 + EPS)), v, codes.INVALID, PF_OUT_OF_RANGE,
                      bounds="[0, 1]")
        self.not_supported(self.present((*VOLTAGES, *CURRENTS, *POWER_FACTORS, "frequency")))


def register_prechecks(df: pd.DataFrame, settings: Settings,
                       limits: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Register profile, step before segmentation: sentinel codes and negative readings."""
    rules = _Rules(df.copy(), limits, settings)
    rules.register_single_row()
    issues = (pd.concat(rules.issues, ignore_index=True)[ISSUE_COLUMNS] if rules.issues
              else pd.DataFrame(columns=ISSUE_COLUMNS))
    return rules.df, issues


def derive_register_total(df: pd.DataFrame) -> pd.DataFrame:
    """Fill an empty total register with T1+T2+T3 when the three tariffs are present.
    Run before segmentation so the derived value takes part in the register checks."""
    out = df.copy()
    need = ("kwh_total", "kwh_t1", "kwh_t2", "kwh_t3")
    if not all(c in out.columns for c in need):
        return out
    ok = (out["kwh_total_q"] == codes.NULL) & out[[f"{t}_q" for t in need[1:]]].isin(USABLE).all(axis=1)
    idx = ok[ok].index
    out.loc[idx, "kwh_total"] = out.loc[idx, ["kwh_t1", "kwh_t2", "kwh_t3"]].sum(axis=1)
    set_quality(out, idx, "kwh_total", codes.VALID_WITH_WARNING, TOTAL_DERIVED, force=True)
    return out


def apply_variable_rules(df: pd.DataFrame, schema: ProfileSchema, settings: Settings,
                         limits: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the rules of ``schema.profile``. Returns (frame, issues)."""
    rules = _Rules(df.copy(), limits, settings)
    if schema.profile is Profile.INTERVAL:
        rules.interval(schema.step_minutes)
    elif schema.profile is Profile.REGISTER:
        rules.register()
    else:
        rules.instrumentation()
    issues = (pd.concat(rules.issues, ignore_index=True)[ISSUE_COLUMNS] if rules.issues
              else pd.DataFrame(columns=ISSUE_COLUMNS))
    return rules.df, issues
