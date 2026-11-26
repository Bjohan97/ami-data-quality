# Validation rules

Every code below is written to `row_reasons` (row scope) or `<variable>_reasons` (variable scope) and,
for value rules, to the `issues_*.csv` table with the observed value, the bounds used and the source of
the limits. Parameters live in `installation.toml` (section in brackets) or `meter_params.csv`.

Scopes: **ROW** affects the whole row · **VARIABLE** one variable · **CROSS** several variables, each with
its own result · **SERIES** decided from neighbouring readings of the same register.

## 1. Time and identity (row scope)

| Code | Profile | Condition | Result |
|---|---|---|---|
| `DATE_INVALID` | all | timestamp does not match the configured format exactly (no inference) | REJECTED |
| `NONEXISTENT_LOCAL_TIME` | interval, instrumentation | local time inside a spring-forward gap | REJECTED |
| `AMBIGUOUS_LOCAL_TIME` | interval, instrumentation | local time inside a fall-back hour; 1st occurrence = daylight time, 2nd = standard time | ACCEPTED, timestamp `VALID_WITH_WARNING` |
| `OFF_GRID` | all | timestamp not on the grid of the profile | REJECTED |
| `SUBHOURLY_IN_HOURLY_PROFILE` | instrumentation | quarter-hour row in an hourly profile | UNSLOTTED (reported, not in the KPI) |
| `OUT_OF_WINDOW` | all | outside the analysis window | REJECTED |
| `METER_ID_MISSING` | all | empty meter id | REJECTED |
| `SERIES_FILTERED` | all | meter id without the configured prefix (legacy reproduction only) | REJECTED |

## 2. Duplicates (row scope)

| Code | Condition | Result |
|---|---|---|
| `DUP_EXACT` | same slot, every original column identical | copy REJECTED, `dup_ref` → kept row |
| `DUP_METADATA` / `DUP_METADATA_CONFLICT` | same slot and measurements, other columns differ | copy REJECTED / kept row flagged |
| `DUP_VALUE_CONFLICT` | same slot, a measured value differs | resolved in the register stage (§4) |

Supply ids (`supply_resolution.csv`): `SUPPLY_UNIQUE`, `SUPPLY_RESOLVED` (method `MASTER_DATA` or
`CROSS_PROFILE`), `SUPPLY_AMBIGUOUS` (method `NONE`, optional suggestion that is explicitly not evidence).
Raw ids are never rewritten.

## 3. Cumulative registers (series scope, register profile)

Run per (meter, register) on single-valued usable readings, after the single-row checks of §5.

| Code | Condition (p = last kept reading, x = current, n = next) | Result |
|---|---|---|
| `REGISTER_SPIKE` | x > n + tol and p ≤ n + tol | INVALID, excluded from the series |
| `REGISTER_ROLLOVER` | x < p − tol and p near the configured register capacity | WARNING, new segment |
| `REGISTER_RESET` | x < p − tol and x ≤ `reset_floor_kwh` [registers] | WARNING, new segment |
| `REGISTER_DECREASE` | x < p − tol and n ≥ p − tol | INVALID, excluded |
| `REGISTER_ROLLBACK` | x < p − tol otherwise (persistent) | SUSPECT, new segment |
| `REGISTER_JUMP` | x − p > P_max × elapsed hours (absolute ceiling when limits are unknown) | INVALID; new segment after it |

`tol` = `tolerance_kwh` [registers] (default 0.001 kWh, the resolution of the exports).

## 4. Value conflicts (register stage)

`decision` / `decision_basis` in `conflicts_*.csv`:

| Decision | When |
|---|---|
| `SELECTED` · `EVIDENCE_MONOTONIC` | monotonic bounds from both anchors leave exactly one candidate |
| `SELECTED` · `EVIDENCE_MONOTONIC_ONESIDED` | the same with one anchor only |
| `SELECTED` · `EVIDENCE_LP1` | interval energy of the span matches exactly one candidate within `max(rel_tol·E, abs_tol_kwh)`, and every other candidate is more than `separation_factor` × tolerance away [reconciliation] |
| `SELECTED` · `EVIDENCE_TARIFF_SUM` | exactly one candidate row satisfies total = T1 + T2 + T3 |
| `SELECTED` · `HEURISTIC_INTERPOLATION` / `HEURISTIC_MEDIAN` | only if `heuristic_tiebreak = true`: the **received** candidate closest to the interpolation / median target; value `SUSPECT` |
| `CONFLICT_UNRESOLVED` | evidence does not separate the candidates |
| `CONFLICT_ALL_ELIMINATED` | a register eliminates every candidate |
| `CONFLICT_INCONSISTENT_REGISTERS` | different registers eliminate different rows |
| `CONFLICT_NO_CONTEXT` | no anchor within `max_neighbor_gap_days` [registers] |
| `CONFLICT_AT_SEGMENT_BOUNDARY` | a register segment starts between the anchors |

Non-selected candidates are REJECTED with `CONFLICT_NOT_SELECTED` or `CONFLICT_CANDIDATE`, never deleted.

## 5. Value rules

### Common

| Code | Profiles | Condition | Result |
|---|---|---|---|
| `NOT_NUMERIC` | all | text that is not a number | INVALID |
| `SENTINEL_FFFF` | interval, instrumentation (registers only if configured) | value equal to a configured code (`sentinels`, `frequency_sentinels`, `register_sentinels` [quality]) | INVALID |
| `NOT_SUPPORTED` | all | variable empty in every row of a meter | not an error |
| `STAT_OUTLIER` | interval, register increments | limits UNKNOWN and value > median + `stat_outlier_k` · 1.4826 · MAD of the meter (skipped when MAD = 0) | WARNING |

### Interval profile

| Code | Condition | Result |
|---|---|---|
| `NEGATIVE_ENERGY` | energy < 0 | INVALID |
| `ENERGY_INTERVAL_OUT_OF_RANGE` | energy > P_max · Δt | INVALID |
| `ABSOLUTE_CEILING` | energy > `absolute_max_kw` · Δt [installation] | INVALID |
| `CONTRACTED_POWER_EXCEEDED` | active energy > P_contracted · (1 + `contracted_margin`) · Δt | WARNING |

### Register profile

| Code | Condition | Result |
|---|---|---|
| `NEGATIVE_ENERGY` | register < 0 (checked before segmentation) | INVALID |
| `TOTAL_DERIVED` | total empty and T1, T2, T3 usable → total = T1 + T2 + T3 | WARNING |
| `TARIFF_SUM_MISMATCH` | \|total − (T1 + T2 + T3)\| > `tariff_tol_kwh` [quality] | CROSS, WARNING on the four registers |
| `CONTRACTED_POWER_EXCEEDED` | daily increment / hours > P_contracted · (1 + margin) | WARNING |
| `LP1_LP2_MISMATCH` | \|increment − interval energy of the covered days\| > max(`rel_tol`·E, `abs_tol_kwh`), all covered days complete | WARNING on the later reading |

### Instrumentation profile

| Code | Condition | Result |
|---|---|---|
| `RELAY_OPEN_CODE` | voltage = `open_voltage_code_v` and relay state = open [relay] | CROSS, voltage INVALID |
| `VOLTAGE_OUT_OF_RANGE` | voltage < 0 or > `voltage_hard_factor` · U_n [quality] | INVALID |
| `VOLTAGE_ZERO` | voltage = 0 (possible outage) | WARNING |
| `VOLTAGE_QUALITY_BAND` | \|V − U_n\| > `voltage_band` · U_n | WARNING |
| `FREQ_OUT_OF_RANGE` | \|f − f_n\| > `frequency_hard_hz` | INVALID |
| `FREQ_QUALITY_BAND` | \|f − f_n\| > `frequency_band_hz` | WARNING |
| `CURRENT_OUT_OF_RANGE` | current < 0 or > `current_hard_factor` · I_max [defaults] | INVALID |
| `CURRENT_ABOVE_IMAX` | current > I_max | WARNING |
| `RELAY_OPEN_CURRENT_INCONSISTENT` | relay open and current > `open_current_tol_a` | CROSS, current SUSPECT |
| `PF_OUT_OF_RANGE` | power factor < 0 or > 1 | INVALID |

## 6. Days (`day_class_*.csv`)

`BORDER_CONFIRMED` (evidence `MANIFEST` or `STRUCTURAL`), `BORDER_SUSPECTED`, `FLEET_LOW_COVERAGE`
(note `SIMULTANEOUS_STOP`), `NORMAL`. Thresholds: `border_share_last_min`, `border_density_min`,
`border_prev_day_cov_min`, `border_suspected_cov_max`, `fleet_low_coverage_max` [coverage].
Meter-day states in `meter_days_*.csv`: `COMPLETE`, `PARTIAL`, `MISSING`.
