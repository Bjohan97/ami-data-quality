"""Synthetic AMI exports for examples, tests and benchmarks.

Everything produced here is **synthetic**: generated from a fixed random seed, not taken from
any utility, customer or meter. Column names follow ``config/column_map.example.toml``.

The three profiles are mutually consistent: the daily register read at 00:00 of day D equals
the start value plus the interval energy of every day before D, and instrumentation currents
are derived from the interval energy. ``inject_anomalies=True`` adds a documented list of
defects (``anomalies.json``) so that the detections of the pipeline can be checked.

Numbers are kept below five consecutive digits on purpose, so they can never be mistaken for a
real identifier by ``tools/check_confidential.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

INTERVAL_HEADER = ["meter_serial", "service_point", "interval_start", "status_code", "active_import_kwh",
                   "active_export_kwh", "reactive_q1_kvarh", "reactive_q2_kvarh", "reactive_q3_kvarh",
                   "reactive_q4_kvarh"]
REGISTER_HEADER = ["meter_serial", "service_point", "reading_date", "status_code", "import_total_kwh",
                   "import_t1_kwh", "import_t2_kwh", "import_t3_kwh", "reactive_pos_kvarh", "reactive_neg_kvarh"]
INSTR_HEADER = ["meter_serial", "service_point", "sample_time", "status_code", "current_l1_a", "current_l2_a",
                "current_l3_a", "voltage_l1_v", "voltage_l2_v", "voltage_l3_v", "frequency_hz",
                "power_factor_a", "power_factor_b", "relay_state"]

# typical residential shape, 24 hourly weights (night valley, morning and evening peaks)
_SHAPE = np.array([0.5, 0.4, 0.4, 0.4, 0.4, 0.5, 0.8, 1.2, 1.1, 0.9, 0.8, 0.8,
                   0.9, 0.9, 0.8, 0.8, 0.9, 1.1, 1.6, 1.9, 1.8, 1.5, 1.0, 0.7])


@dataclass(frozen=True)
class Anomaly:
    id: str
    profile: str
    meter_id: str
    when: str
    description: str
    expected: str


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def generate(out_dir: str | Path, n_meters: int = 12, n_days: int = 7, start: str = "2026-01-04",
             seed: int = 42, inject_anomalies: bool = True) -> dict:
    """Write interval_profile.csv, register_profile.csv, instrumentation_profile.csv,
    meter_groups.csv and anomalies.json. Returns a summary dict."""
    if inject_anomalies and (n_meters < 12 or n_days < 6):
        raise ValueError("inject_anomalies needs at least 12 meters and 6 days")
    if n_meters < 1 or n_days < 1:
        raise ValueError("n_meters and n_days must be >= 1")
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(start, periods=n_days, freq="D")
    border = days[-1] + pd.Timedelta(days=1)                   # extract ends at 00:00 of this day
    meters = [f"MTR-{i:04d}" for i in range(1, n_meters + 1)]
    supply = {m: f"S-{i:04d}" for i, m in enumerate(meters, 1)}
    polyphase = set(meters[-2:])
    scale = dict(zip(meters, rng.uniform(1.5, 9.0, n_meters)))          # kWh per day
    reg0 = dict(zip(meters, rng.uniform(1000, 3000, n_meters).round(3)))

    # --- interval profile ------------------------------------------------------------------
    slot_w = np.repeat(_SHAPE / _SHAPE.sum() / 4, 4)                    # 96 weights summing to 1
    rows_i, energy = [], {}
    for m in meters:
        for d in days:
            kwh = np.round(np.clip(scale[m] * slot_w * rng.normal(1, 0.25, 96), 0, None), 3)
            energy[(m, d)] = kwh
            for s, e in enumerate(kwh):
                t = d + pd.Timedelta(minutes=15 * s)
                q1 = e * rng.uniform(0.1, 0.4)
                rows_i.append([m, supply[m], t.strftime("%d/%m/%Y %H:%M"), "0", _fmt(e), "", _fmt(q1), "0.000",
                               "0.000", "0.000"])
        e0 = np.round(scale[m] * slot_w[0], 3)
        rows_i.append([m, supply[m], border.strftime("%d/%m/%Y %H:%M"), "0", _fmt(e0), "", _fmt(0.0), "0.000",
                       "0.000", "0.000"])

    # --- register profile (read at 00:00; equals start + energy of previous days) -------------
    rows_r = []
    for m in meters:
        total = reg0[m]
        for d in [*days, border]:
            t1, t2 = round(total * 0.6, 3), round(total * 0.3, 3)
            t3 = round(total - t1 - t2, 3)
            rows_r.append([m, supply[m], d.strftime("%d/%m/%Y"), "1", _fmt(total), _fmt(t1), _fmt(t2), _fmt(t3), "", ""])
            if d in energy or (m, d) in energy:
                total = round(total + float(energy[(m, d)].sum()), 3)

    # --- instrumentation profile (hourly) -------------------------------------------------------
    rows_s = []
    for m in meters:
        for d in [*days, border]:
            hours = range(24) if d != border else range(1)
            hourly = energy[(m, d)].reshape(24, 4).sum(axis=1) if (m, d) in energy else np.zeros(24)
            for h in hours:
                v = rng.normal(225, 3)
                pf = rng.uniform(0.85, 0.99)
                i_tot = hourly[h] * 1000 / (v * pf) if hourly[h] > 0 else 0.0
                f = rng.normal(60, 0.02)
                if m in polyphase:
                    cur = [i_tot / 3] * 3
                    vol = [v, rng.normal(225, 3), rng.normal(225, 3)]
                    c_txt, v_txt = [_fmt(c, 1) for c in cur], [_fmt(x, 0) for x in vol]
                else:
                    c_txt, v_txt = [_fmt(i_tot, 1), "", ""], [_fmt(v, 0), "", ""]
                t = d + pd.Timedelta(hours=h)
                rows_s.append([m, supply[m], t.strftime("%d/%m/%Y %H:%M"), "0", *c_txt, *v_txt, _fmt(f, 2),
                               _fmt(pf), "1.000", "1"])

    anomalies: list[Anomaly] = []
    if inject_anomalies:
        anomalies = _inject(rows_i, rows_r, rows_s, meters, days, border, supply)

    def write(name, header, rows):
        # newline="\n": identical bytes on every OS (and identical to the committed example)
        with open(out / name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(";".join(header) + "\n" + "\n".join(";".join(r) for r in rows) + "\n")

    write("interval_profile.csv", INTERVAL_HEADER, rows_i)
    write("register_profile.csv", REGISTER_HEADER, rows_r)
    write("instrumentation_profile.csv", INSTR_HEADER, rows_s)
    groups = pd.DataFrame({"meter_id": meters,
                           "group": ["COMMERCIAL_3PH" if m in polyphase else "RESIDENTIAL_1PH" for m in meters],
                           "dcu_id": [f"DCU-{'A' if i % 2 else 'B'}" for i in range(1, n_meters + 1)],
                           "substation_id": [f"SUB-{1 + (i - 1) * 2 // n_meters:02d}" for i in range(1, n_meters + 1)]})
    groups.to_csv(out / "meter_groups.csv", index=False, lineterminator="\n")
    with open(out / "anomalies.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({
            "note": "SYNTHETIC data generated by ami_dq.synthetic; not real measurements.",
            "seed": seed, "meters": n_meters, "days": n_days, "start": start,
            "anomalies": [a.__dict__ for a in anomalies]}, indent=1))
    return {"interval_rows": len(rows_i), "register_rows": len(rows_r), "instrumentation_rows": len(rows_s),
            "anomalies": len(anomalies)}


def _inject(rows_i, rows_r, rows_s, meters, days, border, supply) -> list[Anomaly]:
    """Apply the documented defects in place. Meter k gets anomaly k (1-based)."""
    m = meters
    d = [x.strftime("%d/%m/%Y") for x in days]
    a: list[Anomaly] = []

    def find(rows, meter, prefix):
        return [i for i, r in enumerate(rows) if r[0] == meter and r[2].startswith(prefix)]

    # 1. exact duplicate interval row
    i = find(rows_i, m[0], f"{d[1]} 10:15")[0]
    rows_i.insert(i + 1, list(rows_i[i]))
    a.append(Anomaly("A01", "interval", m[0], f"{d[1]} 10:15", "exact duplicate row", "DUP_EXACT"))
    # 2. missing block 10:00-11:15 (6 slots)
    for t in ("10:00", "10:15", "10:30", "10:45", "11:00", "11:15"):
        rows_i.pop(find(rows_i, m[1], f"{d[1]} {t}")[0])
    a.append(Anomaly("A02", "interval", m[1], f"{d[1]} 10:00-11:15", "6 missing slots", "PARTIAL day, longest_gap=6"))
    # 3. meter absent for a whole day
    for i in sorted(find(rows_i, m[2], d[2]), reverse=True):
        rows_i.pop(i)
    a.append(Anomaly("A03", "interval", m[2], d[2], "no data for the whole day", "MISSING meter-day"))
    # 4. negative interval energy
    rows_i[find(rows_i, m[3], f"{d[3]} 18:00")[0]][4] = "-0.050"
    a.append(Anomaly("A04", "interval", m[3], f"{d[3]} 18:00", "negative energy", "NEGATIVE_ENERGY"))
    # 5. metadata duplicate: second supply id on every register reading
    for i in sorted(find(rows_r, m[4], ""), reverse=True):
        dup = list(rows_r[i])
        dup[1] = "S-9005"
        rows_r.insert(i + 1, dup)
    a.append(Anomaly("A05", "register", m[4], "all days", f"rows repeated with a second supply id (S-9005); "
                     f"{supply[m[4]]} is the id used by the other profiles",
                     "DUP_METADATA, SUPPLY_RESOLVED by CROSS_PROFILE"))
    # 6. register reset from day 5 on
    idx = find(rows_r, m[5], "")
    base = float(rows_r[idx[4]][4])
    for k in idx[4:]:
        v = float(rows_r[k][4]) - base + 0.4
        rows_r[k][4:8] = [_fmt(v), _fmt(v * 0.6), _fmt(v * 0.3), _fmt(v - round(v * 0.6, 3) - round(v * 0.3, 3))]
    a.append(Anomaly("A06", "register", m[5], d[4], "register restarts near zero (meter reset)", "REGISTER_RESET"))
    # 7. register spike on one day
    k = find(rows_r, m[6], d[2])[0]
    rows_r[k][4] = _fmt(float(rows_r[k][4]) + 4000)
    a.append(Anomaly("A07", "register", m[6], d[2], "isolated jump of +4000 kWh", "REGISTER_SPIKE"))
    # 8. tariff sum mismatch (small enough not to break the monotonicity of T1)
    k = find(rows_r, m[7], d[1])[0]
    rows_r[k][5] = _fmt(float(rows_r[k][5]) - 0.5)
    a.append(Anomaly("A08", "register", m[7], d[1], "T1+T2+T3 differs from total by 0.5 kWh", "TARIFF_SUM_MISMATCH"))
    # 9. relay open for three hours
    for h in ("10:00", "11:00", "12:00"):
        r = rows_s[find(rows_s, m[8], f"{d[1]} {h}")[0]]
        r[4], r[7], r[10], r[11], r[13] = "23.4", "1000", "0.00", "0.000", "0"
    a.append(Anomaly("A09", "instrumentation", m[8], f"{d[1]} 10:00-12:00",
                     "relay open: voltage code 1000, frequency 0, current 23.4 A",
                     "RELAY_OPEN_CODE (voltage), FREQ_OUT_OF_RANGE, RELAY_OPEN_CURRENT_INCONSISTENT (current)"))
    # 10. frequency sentinel
    rows_s[find(rows_s, m[9], f"{d[2]} 08:00")[0]][10] = "655.35"
    a.append(Anomaly("A10", "instrumentation", m[9], f"{d[2]} 08:00", "frequency 655.35 (0xFFFF/100)", "SENTINEL_FFFF"))
    # 11. sub-hourly rows in the hourly profile
    k = find(rows_s, m[10], f"{d[3]} 14:00")[0]
    for mm in ("45", "30", "15"):
        r = list(rows_s[k])
        r[2] = f"{d[3]} 14:{mm}"
        rows_s.insert(k + 1, r)
    a.append(Anomaly("A11", "instrumentation", m[10], f"{d[3]} 14:15-14:45", "3 rows every 15 min in an hourly profile",
                     "UNSLOTTED (SUBHOURLY_IN_HOURLY_PROFILE); counted by the legacy KPI only"))
    # 12. register value conflict: a second, incoherent reading on the same day
    k = find(rows_r, m[11], d[5])[0]
    bad = list(rows_r[k])
    bad[4] = _fmt(float(bad[4]) - 50)
    rows_r.insert(k + 1, bad)
    a.append(Anomaly("A12", "register", m[11], d[5], "two different readings on the same day; one goes 50 kWh "
                     "below the previous day", "SELECTED by EVIDENCE_MONOTONIC"))
    # 13. border day (every profile): extract stops at 00:00 of the day after the last full day
    a.append(Anomaly("A13", "interval+instrumentation", "all", border.strftime("%d/%m/%Y"),
                     "extract truncated: only the 00:00 slot of the last day", "BORDER_CONFIRMED (STRUCTURAL)"))
    return a
