"""Command line: ``ami-dq run``.

Example (synthetic data shipped with the repository)::

    ami-dq run \\
        --config config/installation.example.toml \\
        --column-map config/column_map.example.toml \\
        --interval examples/synthetic/interval_profile.csv \\
        --register examples/synthetic/register_profile.csv \\
        --instrumentation examples/synthetic/instrumentation_profile.csv \\
        --groups examples/synthetic/meter_groups.csv --group-col dcu_id \\
        --legacy --out examples/synthetic/output

Exit codes: 0 = success, 2 = configuration or input-format error.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import Settings, load_installation
from .coverage import Manifest
from .io import ExportFormatError
from .kpi import attribute_differences, kpi_legacy
from .limits import load_meter_groups, load_meter_params
from .pipeline import kpi_variable, process_batch
from .report import write_outputs
from .schema import ConfigError, Profile, load_column_map
from .timegrid import Window


def _ts(value: str | None):
    return pd.Timestamp(value) if value else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ami-dq", description="Validate AMI exports and compute read KPIs.")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="process one batch of exports")
    run.add_argument("--config", required=True, help="installation.toml")
    run.add_argument("--column-map", required=True, help="column_map.toml")
    run.add_argument("--interval", nargs="+", help="15-minute load-profile export(s)")
    run.add_argument("--register", nargs="+", help="daily register export(s)")
    run.add_argument("--instrumentation", nargs="+", help="hourly instrumentation export(s)")
    run.add_argument("--meter-params", help="meter_params.csv (physical limits)")
    run.add_argument("--groups", help="meter_groups.csv (meter -> group / DCU / substation)")
    run.add_argument("--group-col", help="column of --groups used to aggregate the KPI")
    run.add_argument("--window-start", help="analysis window start, local time (inclusive)")
    run.add_argument("--window-end", help="analysis window end, local time (exclusive)")
    run.add_argument("--manifest-start", help="start of the window requested from the source system")
    run.add_argument("--manifest-end", help="end of the window requested from the source system")
    run.add_argument("--legacy", action="store_true", help="also compute the legacy KPI and the attribution")
    run.add_argument("--excel", action="store_true", help="also write summary.xlsx (requires openpyxl)")
    run.add_argument("--out", required=True, help="output folder")
    syn = sub.add_parser("synthetic", help="write a SYNTHETIC example dataset")
    syn.add_argument("--out", required=True)
    syn.add_argument("--meters", type=int, default=12)
    syn.add_argument("--days", type=int, default=7)
    syn.add_argument("--seed", type=int, default=42)
    syn.add_argument("--no-anomalies", action="store_true")
    return ap


def synthetic(args: argparse.Namespace) -> int:
    from .synthetic import generate

    info = generate(args.out, args.meters, args.days, seed=args.seed, inject_anomalies=not args.no_anomalies)
    print(f"synthetic dataset written to {args.out}: {info}")
    return 0


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    settings: Settings = load_installation(args.config)
    schemas = load_column_map(args.column_map)
    files = {p: getattr(args, name) for p, name in ((Profile.INTERVAL, "interval"), (Profile.REGISTER, "register"),
                                                     (Profile.INSTRUMENTATION, "instrumentation"))
             if getattr(args, name)}
    if not files:
        raise ConfigError("CONFIG_INVALID", "give at least one of --interval, --register, --instrumentation")
    missing = [p.value for p in files if p not in schemas]
    if missing:
        raise ConfigError("CONFIG_INVALID", f"column map has no section for {missing}")
    params = load_meter_params(args.meter_params) if args.meter_params else None
    groups = load_meter_groups(args.groups) if args.groups else None
    if args.group_col and (groups is None or args.group_col not in groups.columns):
        raise ConfigError("CONFIG_INVALID", f"--group-col {args.group_col!r} not found in --groups")
    window = Window(_ts(args.window_start), _ts(args.window_end)) if (args.window_start or args.window_end) else None
    manifest = Manifest(_ts(args.manifest_start), _ts(args.manifest_end)) \
        if (args.manifest_start or args.manifest_end) else None

    result = process_batch(files, schemas, settings, params, groups, window=window, manifest=manifest,
                           group_col=args.group_col)
    extra = {}
    if args.legacy:
        prefix = settings.kpi.legacy_series_prefix
        for prof, res in result.profiles.items():
            var = kpi_variable(settings, prof)
            short = prof.value.split("_")[0]
            leg = kpi_legacy(res.frame, prof, var, groups, args.group_col, prefix)
            extra[f"kpi_legacy_{short}"] = leg
            extra[f"kpi_diff_legacy_vs_new_{short}"] = attribute_differences(
                res.frame, prof, var, res.kpi, leg, groups, args.group_col, prefix)
    inputs = {p.value: list(v) for p, v in files.items()}
    write_outputs(result, args.out, settings, inputs, extra, excel=args.excel,
                  run_info={"run_at": datetime.now().isoformat(timespec="seconds"),
                            "seconds": round(time.time() - t0, 2)})
    for prof, res in result.profiles.items():
        acc = (res.frame["row_status"] == "ACCEPTED").sum()
        print(f"{prof.value}: {len(res.frame):,} rows, {acc:,} accepted, {len(res.issues):,} issues, "
              f"{len(res.conflicts):,} conflicts")
    print(f"outputs written to {args.out} ({time.time() - t0:.1f}s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args) if args.command == "run" else synthetic(args)
    except (ConfigError, ExportFormatError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
