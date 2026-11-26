# ami-data-quality

Validation, duplicate resolution and read-performance KPIs for **AMI (Advanced Metering
Infrastructure) smart-meter exports**: 15-minute load profiles, daily cumulative energy registers
and hourly instrumentation profiles.

The tool turns raw head-end exports into data whose quality is known **per variable and per
reading**, with every rejected row and every decision traceable. It then computes the read KPI per
meter, data concentrator (DCU) or substation.

> Status: first complete version (0.0.1). 276 automated tests on synthetic data, line and branch
> coverage 95–100 % per module. See [Limitations](#limitations) before using it on your own data.

**Contents:** [Why](#why) · [What it does](#what-it-does) · [Quick start](#quick-start) ·
[Conventions](#data-conventions) · [Quality model](#quality-model) · [Duplicates and conflicts](#duplicates-and-conflicts) ·
[Day classification](#day-classification) · [KPIs](#kpis) · [Configuration](#configuration) ·
[Outputs](#outputs) · [Testing](#testing-and-validation) · [Performance](#performance) ·
[Limitations](#limitations) · [Origin](#origin-of-the-project)

---

## Why

Meter exports are not clean measurements. In practice they contain:

- **duplicates**: exact copies, and rows that repeat a reading with different metadata (e.g. the same
  meter linked to two supply-point ids);
- **gaps**: missing intervals, missing meter-days, extracts cut in the middle of a day;
- **encoded values** that look like measurements (e.g. a voltage of 1000 V reported while the relay
  is open, a frequency of 655.35 Hz = 0xFFFF/100);
- **register anomalies**: resets after a meter replacement, isolated spikes, roll-backs;
- **profiles that disagree** with each other.

A read-rate KPI computed on such data silently counts duplicates, border days and impossible values.
This project separates **"a reading was received"** from **"the reading is valid"**, explains each
decision, and never invents a reading.

## What it does

| Area | Capability |
|---|---|
| Reading | Encoding fallback (UTF-8 with BOM / UTF-8 / Latin-1), values kept as text until validated, provenance (file, row) |
| Mapping | Export column names → canonical names through a configuration file; no export-specific name in the code |
| Time | Strict date parsing, interval-beginning convention, slot grid per profile, **time-zone aware expected slots (92 / 96 / 100 on DST days)**, non-existent and repeated local times |
| Duplicates | Exact / metadata-only / value conflicts; deterministic kept row; nothing dropped silently |
| Supply ids | Resolution across profiles (`CROSS_PROFILE`), master data, or explicit `SUPPLY_AMBIGUOUS` |
| Registers | Segmentation per (meter, register): reset, decrease, spike, roll-back, roll-over, physically impossible jump |
| Conflicts | Evidence-based selection (monotonic bounds, interval energy, tariff sum); heuristics off by default and always `SUSPECT` |
| Variables | Physical limits per meter / supply / group, sentinel codes, quality bands, relay-open consistency, statistical outliers (warning only) |
| Coverage | `received` / `non_null` / `valid` per slot, meter-day states, longest gap |
| Days | `BORDER_CONFIRMED` (truncated extract, evidence required) vs `BORDER_SUSPECTED` vs `FLEET_LOW_COVERAGE` |
| KPIs | New mode (equivalents and percentages) and **legacy mode** reproducing a count-based KPI, with every difference attributed to a reason |
| Cross-profile | Daily interval energy reconciled against register increments (incl. multi-day spans) |
| Outputs | Deterministic CSV tables, optional Excel summary, run manifest with input and settings hashes |

## Quick start

Requirements: Python ≥ 3.11, pandas ≥ 3.0, numpy ≥ 2.0 (openpyxl for the optional Excel summary).

```bash
pip install -e ".[excel,dev]"        # or run from the source tree with PYTHONPATH=src

# 1. a synthetic example dataset (already committed in examples/synthetic)
ami-dq synthetic --out examples/synthetic

# 2. process it
ami-dq run \
  --config config/installation.example.toml \
  --column-map config/column_map.example.toml \
  --interval examples/synthetic/interval_profile.csv \
  --register examples/synthetic/register_profile.csv \
  --instrumentation examples/synthetic/instrumentation_profile.csv \
  --groups examples/synthetic/meter_groups.csv --group-col dcu_id \
  --legacy --excel --out examples/synthetic/output
```

Without installing: `PYTHONPATH=src python -m ami_dq run …` (same arguments).

The example contains 13 documented defects (duplicate rows, missing slots, a meter reset, a register
spike, a relay-open period, a truncated last day…). [examples/synthetic/README.md](examples/synthetic/README.md)
lists each one with the detection it must produce, and a test checks all of them.

To use your own exports, copy the example configuration files to `config/local/` (git-ignored) and
map your column names in `column_map.local.toml`.

## Data conventions

| Profile | Grid | Timestamp meaning |
|---|---|---|
| Interval profile (DLMS "load profile 1") | 15 min | **beginning** of the interval; the interval belongs to the local date of its start |
| Register profile (daily billing registers) | 1 per day | cumulative register **read at 00:00** of the date; daily energy of D = R(D+1) − R(D) |
| Instrumentation profile | 60 min | instantaneous values at the hour; 15-minute rows are kept as `UNSLOTTED` |

- Timestamps are local wall-clock time, interpreted in the configured **IANA time zone**
  (`America/Lima`, `Europe/Madrid`, `Europe/Berlin`…). Expected slots per day come from the real length
  of the local day: 96 intervals normally, **92 / 100 on spring-forward / fall-back days**.
- A non-existent local time (spring-forward gap) is rejected. In the repeated hour (fall-back) two rows
  of the same meter and timestamp are two different intervals, not a duplicate.
- Timestamps are not converted to UTC.

## Quality model

Every measured variable `v` of every row gets four columns: `v_raw` (text as read, never changed),
`v` (numeric value; empty when unusable), `v_q` (quality) and `v_reasons` (rule codes).

| `v_q` | Meaning | Counts as `valid` |
|---|---|---|
| `VALID` | passes every applicable rule | yes |
| `VALID_WITH_WARNING` | possible but unusual (quality band, contracted power exceeded, statistical outlier, reset…) | yes |
| `SUSPECT` | inconsistent, but it is unknown which value is wrong; or picked by a heuristic | no |
| `INVALID` | physically impossible with known parameters, encoded value, or evidence of error | no |
| `NULL` / `NOT_SUPPORTED` | empty cell / variable never reported by that meter | no |
| `CONFLICT` | unresolved disagreement between duplicate rows | no |

Rules touch only the variables they are about. With the relay open, for instance, the voltage code is
`INVALID`, the frequency of 0 Hz is `INVALID` and a non-zero current is `SUSPECT`, while the interval
energy of the same meter is not affected. Row-level status (`ACCEPTED` / `REJECTED` / `UNSLOTTED`) only
depends on row-scope rules (timestamp, grid, exact copy).

The full rule catalogue is in **[docs/validation_rules.md](docs/validation_rules.md)**.

## Duplicates and conflicts

1. **Exact duplicates**: the copy with the lowest (file, row) is kept and the others are rejected with a
   reference to it.
2. **Metadata-only duplicates**: the measurements are identical (numerically, `0.12 == 0.120`) but another
   column differs. One row is kept, and every observed value is listed in the duplicates table. Supply ids
   are resolved separately (`UNIQUE`, `MASTER_DATA`, `CROSS_PROFILE` or `SUPPLY_AMBIGUOUS`); a majority of
   days is reported as a suggestion, never as evidence.
3. **Value conflicts** in a cumulative register:
   - candidates are whole received rows (registers of different rows are never combined);
   - references (**anchors**) must be single-valued, usable, in the same register segment, within 7 days,
     and never the result of another conflict resolution;
   - monotonic bounds only **eliminate** candidates;
   - ties are broken only by **evidence**: interval energy with a separation margin, or tariff sum;
   - without evidence the conflict is **kept** (`CONFLICT`). The slot still counts as received, and every
     candidate, anchor and test is written to `conflicts_*.csv`.

`decision_basis` always says which: `EVIDENCE_*`, `HEURISTIC_*` (opt-in, `SUSPECT`) or `NONE`.

## Day classification

| Class | Rule | In the headline KPI |
|---|---|---|
| `BORDER_CONFIRMED` | first/last day of the extract **and** evidence of truncation: an extraction manifest that cuts the day, or the whole fleet stopping at the same slot with dense data before it and a normal neighbouring day | excluded (still listed) |
| `BORDER_SUSPECTED` | first/last day with low coverage, without that evidence | kept, flagged |
| `FLEET_LOW_COVERAGE` | any other day with low median coverage (`SIMULTANEOUS_STOP` noted) | kept, flagged |
| `NORMAL` | otherwise | kept |

A real communication outage must stay visible; only a demonstrably truncated extract is excluded.

## KPIs

For a group g (meter, DCU, substation…) and day d, with E(d) the expected slots of the day and M(g, d)
the meters of the group:

```
received_equiv = Σ received / E(d)
read_equiv     = Σ non_null / E(d)         # same criterion as a count-based legacy KPI
valid_equiv    = Σ valid    / E(d)
read_pct       = read_equiv  / M(g,d) · 100
valid_pct      = valid_equiv / M(g,d) · 100
```

A slot counts once at most, so duplicates cannot inflate the KPI. Invariant (tested):
`valid ≤ non_null ≤ received ≤ E · M`.

**Legacy mode** reproduces a count-based KPI: non-null values per (group, day) divided by a fixed
96 / 1 / 24, counting sub-hourly rows of the hourly profile, keeping border days, with an optional
serial-prefix filter and window, and dropping meters without a group.
`kpi_diff_legacy_vs_new_*.csv` attributes every difference to `SUBHOURLY_ROWS`, `SERIES_FILTER`,
`WINDOW`, `UNMAPPED` or `EXPECTED_SLOTS`; the remainder `OTHER` must be zero.

## Configuration

| File | Content |
|---|---|
| `installation.toml` | time zone, nominal voltage and frequency, thresholds, register and coverage settings, KPI variables |
| `column_map.toml` | export column names → canonical names, date format, separator, grid step |
| `meter_params.csv` | physical parameters by `meter_id`, `supply_id` or `group`: phases, U_n, I_max, contracted power, register capacity |
| `meter_groups.csv` | meter → group / DCU / substation |

Physical limit: `P_max = phases · U_n · k_U · I_max / 1000` (kW). It bounds interval energy, daily
increments (with the real hours of the local day) and current. Each parameter is resolved with the
precedence meter > supply > group > inferred > default; `limits_source` reports the weakest source used.
Unknown limits fall back to an absolute ceiling plus statistical warnings, never to a guessed limit.

Examples with fictitious values are in [config/](config/). The configuration is validated at start-up:
unknown keys, impossible values or an unknown time zone stop the run with exit code 2.

## Outputs

Per profile: `readings_*`, `rejected_rows_*`, `issues_*` (one row per rule fired, with observed value,
bounds and limits source), `duplicates_*`, `conflicts_*`, `register_segments_*`, `limits_*`,
`meter_days_*`, `day_class_*`, `kpi_*`, `kpi_headline_*`, optionally `kpi_legacy_*` and
`kpi_diff_legacy_vs_new_*`. Across profiles: `supply_resolution.csv` and `reconciliation.csv`.
`run_manifest.json` records the version, a settings hash and the SHA-256 of every input file.

CSV outputs are byte-identical between runs with the same inputs and configuration.

## Testing and validation

```bash
python -m pytest --cov=ami_dq --cov-branch
```

- **276 tests**, all on synthetic data built inside the tests. Each rule has a test with its input,
  expected result, quality code and reason.
- **Anomaly test:** the committed example dataset must produce exactly the documented detections, and
  nothing else may be flagged as invalid.
- **Regression:** golden snapshots of the legacy-mode and new-mode KPI (`tests/golden/`), determinism and
  row-order invariance tests.
- **Coverage is not validation.** It only shows which code ran; the functional evidence comes from the
  expected values of each test.
- During development, the legacy mode was also compared locally with the original implementation it
  replaces, on non-public data, at the level of each meter-day. Those data and results are not part of
  this repository.

## Performance

On a synthetic dataset of 1,300 meters over 7 days (≈ 875,000 interval rows), reading, time grid and
de-duplication take about 3 s, and the full validation up to the KPI about 12 s on a desktop machine.
Details and the command to reproduce them: [docs/benchmark_synthetic.md](docs/benchmark_synthetic.md).

## Limitations

- **Status codes** of the meters are kept but not interpreted (their semantics are manufacturer-specific).
- **Power factor**: only the physical range [0, 1] is checked; which column of an export carries the
  meaningful PF depends on the meter convention.
- The **relay-open voltage code** (1000 V) and the frequency sentinel are configurable values observed
  for one meter family, not universal constants.
- **Physical limits** are only as good as the configured nameplate data; without them only an absolute
  ceiling and statistical warnings apply.
- The **statistical outlier** rule is noisy on 15-minute data (consumption is irregular). It only produces
  warnings, but its threshold should be tuned per fleet.
- **No gap estimation** (the "E" of VEE) yet. If added, estimated values will be flagged `ESTIMATED` and
  back-tested.
- **Interval-profile conflicts** cannot yet use register evidence; they stay `CONFLICT_UNRESOLVED`.
- `output_utc` is reserved in the configuration but **not implemented**: outputs are in local time.
- Only one export layout has been exercised end-to-end; other layouts need their own column map.
- The aggregation by DCU / substation is tested on synthetic mappings only.

## Project layout

```
src/ami_dq/   io · schema · timegrid · dedup · variables · limits · rules/{row,register,variable}
              coverage · kpi · reconcile · pipeline · report · cli · synthetic
config/       example configuration (fictitious values)
examples/     synthetic example dataset and its documented anomalies
tests/        pytest suite (synthetic data only) and golden snapshots
tools/        confidential-content check (pre-commit) and synthetic benchmark
docs/         validation rules, benchmark, Spanish technical notes
```

## Origin of the project

This is an independent reimplementation, written from scratch, of tools I originally built to automate
the processing of AMI data while working at an engineering firm in Peru. It contains no code, data,
customer names or internal information from that work. Every dataset in the repository is synthetic.
Developed with AI assistance (Claude), which is credited as co-author in the commits.

Spanish technical notes: [docs/README_es.md](docs/README_es.md).

## Related projects

- [ami-meter-health-scoring](https://github.com/Bjohan97/ami-meter-health-scoring): health scores and
  field-inspection priorities per meter. It reads the outputs of this tool directly (`ami-health from-ami-dq`).
- [ami-field-tools](https://github.com/Bjohan97/ami-field-tools): idempotent DLMS/COSEM configuration tasks
  (Get, check compliance, Set only where needed).

## Author

Brayam Martinez — mechanical and electrical engineering graduate (Peru), working on energy
efficiency, electrical systems and smart-metering data.

## License

[MIT](LICENSE) © 2026 Brayam Martinez
