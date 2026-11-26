# ami-data-quality

> **Status: work in progress — stage 0 (project skeleton).** No processing logic is implemented yet. This README will be completed once the validation pipeline is implemented and tested.

Planned scope: a Python toolkit that validates AMI (Advanced Metering Infrastructure) smart-meter exports and computes read-performance KPIs:

- **Load profiles at 15-minute intervals** (interval-beginning timestamps)
- **Daily cumulative energy registers** (total and per-tariff)
- **Hourly instrumentation profiles** (voltage, current, frequency, power factor)

Design principles:

- Original values are never overwritten; every rejected row and every decision is traceable.
- Data quality is tracked **per variable**, not only per row.
- No reading is ever invented: heuristic choices are flagged `SUSPECT`, unresolved conflicts stay `CONFLICT`.
- Physical limits, time zones and thresholds are configuration, not code.
- All example data in this repository is **synthetic**.

## Repository layout

```
src/ami_dq/          library code (no GUI)
config/              example configuration files (fictitious values)
tests/               automated tests (synthetic data only)
examples/synthetic/  synthetic example datasets
tools/               maintenance scripts (e.g. confidential-pattern check)
docs/                documentation
```
