"""Per-variable and cross rules (matrix sections E-F: LIM-04..11, NUL-*, SEN-*, CRS-*, RNG-*).

Synthetic data only.
"""

import numpy as np
import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.config import InstallationDefaults, Settings
from ami_dq.dedup import deduplicate
from ami_dq.limits import resolve_limits, to_register_limits
from ami_dq.rules import variable as V
from ami_dq.rules.register import process_registers
from ami_dq.rules.variable import apply_variable_rules, derive_register_total, register_prechecks
from ami_dq.schema import Profile, ProfileSchema
from ami_dq.timegrid import assign_time
from ami_dq.variables import USABLE, init_variables

LIMA = "America/Lima"
INTERVAL = ProfileSchema(Profile.INTERVAL, "%d/%m/%Y %H:%M", step_minutes=15,
                         columns={c: c for c in ("meter_id", "ts", "kwh_import", "kwh_export", "kvarh_q1")})
REGISTER = ProfileSchema(Profile.REGISTER, "%d/%m/%Y",
                         columns={c: c for c in ("meter_id", "ts", "kwh_total", "kwh_t1", "kwh_t2", "kwh_t3")})
INSTR = ProfileSchema(Profile.INSTRUMENTATION, "%d/%m/%Y %H:%M", step_minutes=60,
                      columns={c: c for c in ("meter_id", "ts", "current_l1", "current_l2", "voltage_l1",
                                              "frequency", "pf_a", "relay_state")})


def params(**kw):
    """meter_params for MTR-0001."""
    row = {"key_type": "meter_id", "key": "MTR-0001", "phases": np.nan, "u_nom_v": np.nan, "i_max_a": np.nan,
           "p_contracted_kw": np.nan, "register_max_kwh": np.nan}
    row.update(kw)
    return pd.DataFrame([row])


MONO_60 = params(phases=1, u_nom_v=220, i_max_a=60)            # P_max 14.52 kW -> 3.63 kWh / 15 min
TRI_100 = params(phases=3, u_nom_v=220, i_max_a=100)           # 72.6 kW -> 18.15 kWh / 15 min


def build(records, schema, meter_params=None, settings=None):
    settings = settings or Settings()
    df = pd.DataFrame(records)
    for c in schema.measured:
        if c not in df.columns:
            df[c] = None
    df = df.astype(object).where(df.notna(), None)
    for c in schema.measured:
        df[c] = df[c].map(lambda x: None if x is None else str(x))
    df.insert(0, "src_row", range(1, len(df) + 1))
    df.insert(0, "src_file", "synthetic.csv")
    f = init_variables(deduplicate(assign_time(df, schema, settings.timezone), schema).frame, schema)
    limits = resolve_limits(f["meter_id"].dropna().unique(), settings, meter_params)
    pre_issues = None
    if schema.profile is Profile.REGISTER:
        f, pre_issues = register_prechecks(f, settings, limits)
        f = derive_register_total(f)
        f = process_registers(f, schema, settings.timezone, settings.registers,
                              to_register_limits(limits, settings)).frame
    f, issues = apply_variable_rules(f, schema, settings, limits)
    if pre_issues is not None and len(pre_issues):
        issues = pd.concat([pre_issues, issues], ignore_index=True)
    return f, issues


def interval(values, var="kwh_import", meter_params=None, **kw):
    recs = [dict(meter_id="MTR-0001", ts=f"05/01/2026 {i // 4:02d}:{(i % 4) * 15:02d}", **{var: v})
            for i, v in enumerate(values)]
    return build(recs, INTERVAL, meter_params, **kw)


def qv(frame, var, i=0):
    r = frame.iloc[i]
    return r[f"{var}_q"], r[f"{var}_reasons"], r[var]


# ===================================================================================
# LIM — limits applied to values
# ===================================================================================

def test_LIM_04_interval_energy_above_single_phase_limit_is_invalid():
    f, issues = interval(["3.70", "3.60"], meter_params=MONO_60)
    assert qv(f, "kwh_import", 0)[:2] == (codes.INVALID, V.ENERGY_INTERVAL_OUT_OF_RANGE)
    assert np.isnan(qv(f, "kwh_import", 0)[2]) and f.iloc[0]["kwh_import_raw"] == "3.70"
    assert qv(f, "kwh_import", 1)[0] == codes.VALID
    i = issues.iloc[0]
    assert (i.rule_id, i.bounds, i.limits_source, i.observed) == (V.ENERGY_INTERVAL_OUT_OF_RANGE, "3.63", "METER", "3.70")


def test_LIM_05_same_value_is_valid_for_a_three_phase_meter():
    f, _ = interval(["8.09"], meter_params=TRI_100)
    assert qv(f, "kwh_import")[0] == codes.VALID


def test_LIM_06_contracted_power_is_a_warning():
    p = params(phases=1, u_nom_v=220, i_max_a=60, p_contracted_kw=5)      # 5 * 1.1 * 0.25 = 1.375
    f, _ = interval(["2.0"], meter_params=p)
    assert qv(f, "kwh_import")[:2] == (codes.VALID_WITH_WARNING, V.CONTRACTED_POWER_EXCEEDED)


def test_LIM_07_unknown_limits_absolute_ceiling():
    f, issues = interval(["300"])                                         # 1200 kW > 1000 kW
    assert qv(f, "kwh_import")[:2] == (codes.INVALID, V.ABSOLUTE_CEILING)
    assert issues.iloc[0].limits_source == "UNKNOWN"


def register_series(totals, **kw):
    recs = [dict(meter_id="MTR-0001", ts=f"{i + 1:02d}/01/2026", kwh_total=str(t)) for i, t in enumerate(totals)]
    return build(recs, REGISTER, **kw)


def test_LIM_08_unknown_limits_statistical_outlier_is_only_a_warning():
    incs = [1.5, 2.5, 2.0, 1.5, 2.5, 2.0, 20.0]                           # median 2, MAD 0.5
    f, _ = register_series(list(np.cumsum([1000.0, *incs])))
    last = f.iloc[-1]
    assert (last.kwh_total_q, last.kwh_total_reasons) == (codes.VALID_WITH_WARNING, V.STAT_OUTLIER)
    assert (f.iloc[:-1]["kwh_total_q"] == codes.VALID).all()


def test_LIM_09_statistical_rule_skipped_when_mad_is_zero():
    f, _ = register_series([100, 100, 100, 100, 103])
    assert (f["kwh_total_q"] == codes.VALID).all()


def test_statistical_rule_not_applied_when_limits_are_known():
    incs = [1.5, 2.5, 2.0, 1.5, 2.5, 2.0, 20.0]
    f, _ = register_series(list(np.cumsum([1000.0, *incs])), meter_params=TRI_100)
    assert f.iloc[-1].kwh_total_q == codes.VALID


def test_LIM_08b_interval_statistical_outlier():
    vals = ["0.10", "0.12", "0.11", "0.10", "0.12", "0.11", "2.00"]
    f, _ = interval(vals)
    assert qv(f, "kwh_import", 6)[:2] == (codes.VALID_WITH_WARNING, V.STAT_OUTLIER)


def test_register_contracted_power_on_daily_increments():
    p = params(phases=1, u_nom_v=220, i_max_a=60, p_contracted_kw=1)      # 1.1 kW -> 26.4 kWh/day
    f, _ = register_series([1000, 1010, 1040], meter_params=p)
    assert f.iloc[1].kwh_total_q == codes.VALID
    assert (f.iloc[2].kwh_total_q, f.iloc[2].kwh_total_reasons) == (codes.VALID_WITH_WARNING, V.CONTRACTED_POWER_EXCEEDED)


def instr(rows, meter_params=None, **kw):
    recs = [dict(meter_id="MTR-0001", ts=f"05/01/2026 {i:02d}:00", **r) for i, r in enumerate(rows)]
    return build(recs, INSTR, meter_params, **kw)


def test_LIM_11_current_warning_and_invalid():
    f, _ = instr([dict(current_l1="70"), dict(current_l1="95"), dict(current_l1="50")], meter_params=MONO_60)
    assert qv(f, "current_l1", 0)[:2] == (codes.VALID_WITH_WARNING, V.CURRENT_ABOVE_IMAX)
    assert qv(f, "current_l1", 1)[:2] == (codes.INVALID, V.CURRENT_OUT_OF_RANGE)
    assert qv(f, "current_l1", 2)[0] == codes.VALID


def test_current_without_known_imax_only_rejects_negatives():
    f, _ = instr([dict(current_l1="500"), dict(current_l1="-1")])
    assert qv(f, "current_l1", 0)[0] == codes.VALID
    assert qv(f, "current_l1", 1)[:2] == (codes.INVALID, V.CURRENT_OUT_OF_RANGE)


# ===================================================================================
# NUL — null values
# ===================================================================================

def test_NUL_01_null_value_stays_null_without_an_issue():
    f, issues = interval([None, "0.1"])
    assert qv(f, "kwh_import", 0)[0] == codes.NULL
    assert issues.empty


def test_NUL_02_variable_never_reported_by_a_meter_is_not_supported():
    f, _ = instr([dict(current_l1="5", voltage_l1="225"), dict(current_l1="6", voltage_l1="226")])
    assert set(f["current_l2_q"]) == {codes.NOT_SUPPORTED}
    assert set(f["current_l1_q"]) == {codes.VALID}


def test_NUL_02b_occasional_nulls_stay_null():
    f, _ = instr([dict(current_l2="5"), dict(current_l2=None)])
    assert f["current_l2_q"].tolist() == [codes.VALID, codes.NULL]


def test_NUL_03_total_derived_from_tariffs():
    recs = [dict(meter_id="MTR-0001", ts="01/01/2026", kwh_total=None, kwh_t1="100", kwh_t2="20", kwh_t3="5")]
    f, _ = build(recs, REGISTER)
    assert qv(f, "kwh_total")[0::2] == (codes.VALID_WITH_WARNING, 125.0)
    assert V.TOTAL_DERIVED in qv(f, "kwh_total")[1]
    assert f.iloc[0]["kwh_total_raw"] is pd.NA or pd.isna(f.iloc[0]["kwh_total_raw"])


def test_derive_total_requires_all_tariffs():
    recs = [dict(meter_id="MTR-0001", ts="01/01/2026", kwh_total=None, kwh_t1="100", kwh_t2=None, kwh_t3="5")]
    f, _ = build(recs, REGISTER)
    assert qv(f, "kwh_total")[0] in (codes.NULL, codes.NOT_SUPPORTED)


# ===================================================================================
# SEN — sentinels / CRS — cross rules
# ===================================================================================

def test_SEN_01_relay_open_voltage_code():
    f, issues = instr([dict(voltage_l1="1000", relay_state="0", frequency="0", current_l1="23.4", pf_a="0")])
    assert qv(f, "voltage_l1")[:2] == (codes.INVALID, V.RELAY_OPEN_CODE)
    assert f.iloc[0].row_status == codes.ACCEPTED
    assert "CROSS" in set(issues[issues.variable == "voltage_l1"].scope)


def test_SEN_02_1000_volts_with_relay_closed_is_out_of_range():
    f, _ = instr([dict(voltage_l1="1000", relay_state="1")])
    assert qv(f, "voltage_l1")[:2] == (codes.INVALID, V.VOLTAGE_OUT_OF_RANGE)


def test_SEN_03_frequency_code():
    f, _ = instr([dict(frequency="655.35")])
    assert qv(f, "frequency")[:2] == (codes.INVALID, V.SENTINEL_FFFF)


@pytest.mark.parametrize("var", ["current_l1", "voltage_l1", "pf_a"])
def test_SEN_04_exact_ffff_code(var):
    f, _ = instr([{var: "65535"}])
    assert qv(f, var)[:2] == (codes.INVALID, V.SENTINEL_FFFF)


def test_SEN_04b_near_but_not_the_code_falls_to_the_range_rule():
    f, _ = instr([dict(voltage_l1="65236")])
    assert qv(f, "voltage_l1")[:2] == (codes.INVALID, V.VOLTAGE_OUT_OF_RANGE)


def test_SEN_04c_interval_code():
    f, _ = interval(["65535"])
    assert qv(f, "kwh_import")[1].startswith(V.SENTINEL_FFFF)


def test_SEN_04d_large_cumulative_register_is_not_a_code():
    # regression for a real-data finding: cumulative registers legitimately exceed 65 535 kWh
    f, issues = register_series([65535.0, 70000.0, 70050.5])
    assert (f["kwh_total_q"] == codes.VALID).all()
    assert not (issues.rule_id == V.SENTINEL_FFFF).any()


def test_SEN_04e_register_code_only_when_configured():
    from ami_dq.config import QualitySettings

    s = Settings(quality=QualitySettings(register_sentinels=(99999999.0,)))
    f, _ = register_series([1000.0, 99999999.0, 1002.0], settings=s)
    assert qv(f, "kwh_total", 1)[:2] == (codes.INVALID, V.SENTINEL_FFFF)   # not mistaken for a spike
    assert qv(f, "kwh_total", 2)[0] == codes.VALID                         # the series is undisturbed


def test_negative_register_never_enters_the_series():
    f, _ = register_series([1000.0, -5.0, 1002.0])
    assert qv(f, "kwh_total", 1)[:2] == (codes.INVALID, V.NEGATIVE_ENERGY)
    assert qv(f, "kwh_total", 2)[0] == codes.VALID


def test_SEN_05_daily_mean_excludes_the_relay_code():
    f, _ = instr([dict(voltage_l1="225", relay_state="1"), dict(voltage_l1="226", relay_state="1"),
                  dict(voltage_l1="1000", relay_state="0"), dict(voltage_l1="224", relay_state="1")])
    usable = f[f["voltage_l1_q"].isin(USABLE)]
    assert usable["voltage_l1"].mean() == pytest.approx(225.0)
    assert f["voltage_l1"].mean() == pytest.approx(225.0)               # invalid value emptied


def test_CRS_01_relay_open_each_variable_gets_its_own_result():
    f, _ = instr([dict(voltage_l1="1000", relay_state="0", frequency="0", current_l1="23.4", pf_a="0")])
    assert qv(f, "voltage_l1")[:2] == (codes.INVALID, V.RELAY_OPEN_CODE)
    assert qv(f, "frequency")[0] == codes.INVALID and V.FREQ_OUT_OF_RANGE in qv(f, "frequency")[1]
    assert qv(f, "current_l1")[:2] == (codes.SUSPECT, V.RELAY_OPEN_CURRENT_INCONSISTENT)
    assert qv(f, "current_l1")[2] == 23.4                                 # SUSPECT values are kept
    assert qv(f, "pf_a")[0] == codes.VALID                                # PF is not interpreted


def test_CRS_02_relay_open_with_zero_current_is_consistent():
    f, _ = instr([dict(relay_state="0", current_l1="0.0")])
    assert qv(f, "current_l1")[0] == codes.VALID


def test_CRS_03_an_invalid_voltage_does_not_affect_other_variables():
    f, _ = instr([dict(voltage_l1="310", current_l1="5", frequency="60")])
    assert qv(f, "voltage_l1")[:2] == (codes.INVALID, V.VOLTAGE_OUT_OF_RANGE)
    assert qv(f, "current_l1")[0] == qv(f, "frequency")[0] == codes.VALID


def test_relay_open_does_not_touch_interval_energy():
    # the relay rule exists only in the instrumentation profile
    f, _ = interval(["0.05"])
    assert qv(f, "kwh_import")[0] == codes.VALID


# ===================================================================================
# RNG — physical ranges
# ===================================================================================

def test_RNG_01_voltage_physical_limit():
    f, _ = instr([dict(voltage_l1="310"), dict(voltage_l1="299")])
    assert qv(f, "voltage_l1", 0)[0] == codes.INVALID
    assert qv(f, "voltage_l1", 1)[:2] == (codes.VALID_WITH_WARNING, V.VOLTAGE_QUALITY_BAND)


def test_RNG_02_voltage_quality_band_is_a_warning():
    f, _ = instr([dict(voltage_l1="250"), dict(voltage_l1="225"), dict(voltage_l1="197")])
    assert [qv(f, "voltage_l1", i)[0] for i in range(3)] == [codes.VALID_WITH_WARNING, codes.VALID,
                                                             codes.VALID_WITH_WARNING]


def test_RNG_02b_quality_band_uses_the_configured_nominal_voltage():
    f, _ = instr([dict(voltage_l1="250")], settings=Settings(nominal_voltage_v=230))   # 230 +/- 10 % = 207-253
    assert qv(f, "voltage_l1")[0] == codes.VALID


def test_voltage_zero_is_a_possible_outage_not_an_error():
    f, _ = instr([dict(voltage_l1="0"), dict(voltage_l1="-5")])
    assert qv(f, "voltage_l1", 0)[:2] == (codes.VALID_WITH_WARNING, V.VOLTAGE_ZERO)
    assert qv(f, "voltage_l1", 1)[:2] == (codes.INVALID, V.VOLTAGE_OUT_OF_RANGE)


def test_RNG_03_power_factor_range():
    f, _ = instr([dict(pf_a="1.04"), dict(pf_a="-0.2"), dict(pf_a="0.85")])
    assert [qv(f, "pf_a", i)[0] for i in range(3)] == [codes.INVALID, codes.INVALID, codes.VALID]
    assert qv(f, "pf_a", 0)[1] == V.PF_OUT_OF_RANGE


def test_RNG_04_frequency_hard_limit_and_band():
    f, _ = instr([dict(frequency="53"), dict(frequency="61.5"), dict(frequency="60.02")])
    assert qv(f, "frequency", 0)[:2] == (codes.INVALID, V.FREQ_OUT_OF_RANGE)
    assert qv(f, "frequency", 1)[:2] == (codes.VALID_WITH_WARNING, V.FREQ_QUALITY_BAND)
    assert qv(f, "frequency", 2)[0] == codes.VALID


def test_RNG_05_negative_interval_energy():
    f, _ = interval(["-0.01"])
    assert qv(f, "kwh_import")[:2] == (codes.INVALID, V.NEGATIVE_ENERGY)


def test_RNG_06_negative_reactive_energy():
    f, _ = interval(["-0.002"], var="kvarh_q1")
    assert qv(f, "kvarh_q1")[:2] == (codes.INVALID, V.NEGATIVE_ENERGY)


def test_RNG_06b_negative_register():
    f, _ = register_series([-5.0])
    assert V.NEGATIVE_ENERGY in qv(f, "kwh_total")[1]


def test_RNG_07_tariff_sum_mismatch_warns_all_four_registers():
    recs = [dict(meter_id="MTR-0001", ts="01/01/2026", kwh_total="100", kwh_t1="80", kwh_t2="15", kwh_t3="3")]
    f, issues = build(recs, REGISTER)
    for v in ("kwh_total", "kwh_t1", "kwh_t2", "kwh_t3"):
        assert qv(f, v)[:2] == (codes.VALID_WITH_WARNING, V.TARIFF_SUM_MISMATCH)
    assert set(issues.scope) == {"CROSS"}


def test_tariff_sum_within_tolerance():
    recs = [dict(meter_id="MTR-0001", ts="01/01/2026", kwh_total="100.005", kwh_t1="80", kwh_t2="17", kwh_t3="3")]
    f, _ = build(recs, REGISTER)
    assert qv(f, "kwh_total")[0] == codes.VALID


def test_issue_table_columns_and_rejected_rows_are_ignored():
    recs = [dict(meter_id="MTR-0001", ts="05/01/2026 10:07", kwh_import="-1"),      # off grid -> rejected
            dict(meter_id="MTR-0001", ts="05/01/2026 10:15", kwh_import="-1")]
    f, issues = build(recs, INTERVAL)
    assert list(issues.columns) == V.ISSUE_COLUMNS
    assert len(issues) == 1 and issues.iloc[0].src_row == 2
    assert f.iloc[0]["kwh_import_q"] == codes.VALID                    # rejected rows are not evaluated
