"""Output files of a run (stage 13).

Data files are deterministic: the same inputs and configuration give byte-identical CSVs (no
run timestamp inside them). Run metadata - version, configuration hash, input hashes, row
counts and the run time - goes to ``run_manifest.json`` only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

from . import __version__, codes
from .config import Settings
from .pipeline import BatchResult

PROFILE_SHORT = {"interval_profile": "interval", "register_profile": "register",
                 "instrumentation_profile": "instrumentation"}


def _csv(df: pd.DataFrame | None, path: Path) -> int:
    if df is None:
        return 0
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            fmt = "%Y-%m-%d" if (out[c].dropna().dt.normalize() == out[c].dropna()).all() else "%Y-%m-%d %H:%M"
            out[c] = out[c].dt.strftime(fmt)
    out.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    return len(out)


def _readings_columns(frame: pd.DataFrame) -> list[str]:
    lead = ["src_file", "src_row", "meter_id", "supply_id_raw", "supply_id_selected", "ts_local", "fold",
            "local_date", "slot_index", "row_status", "row_reasons", "dup_group_id", "dup_type", "dup_ref",
            "limits_source"]
    var_cols = [c for c in frame.columns if c.endswith(("_raw", "_q", "_reasons", "_segment"))
                and c not in ("supply_id_raw", "row_reasons")]
    values = sorted({c[:-2] for c in frame.columns if c.endswith("_q") and c != "ts_q"})
    ordered = []
    for v in values:
        ordered += [c for c in (f"{v}_raw", v, f"{v}_q", f"{v}_reasons", f"{v}_segment") if c in frame.columns]
    rest = [c for c in var_cols if c not in ordered]
    return [c for c in lead if c in frame.columns] + ordered + rest


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _settings_dict(s: Settings) -> dict:
    def conv(o):
        if is_dataclass(o):
            return {k: conv(v) for k, v in asdict(o).items()}
        if isinstance(o, tuple):
            return list(o)
        return o
    return conv(s)


def write_outputs(result: BatchResult, out_dir: str | Path, settings: Settings, inputs: dict[str, list[str]],
                  extra: dict[str, pd.DataFrame] | None = None, excel: bool = False,
                  run_info: dict | None = None) -> dict:
    """Write every table of ``result`` to ``out_dir``. Returns the manifest written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for prof, res in result.profiles.items():
        p = PROFILE_SHORT[prof.value]
        f = res.frame
        counts[f"readings_{p}"] = _csv(f[_readings_columns(f)], out / f"readings_{p}.csv")
        counts[f"rejected_rows_{p}"] = _csv(f[f["row_status"] == codes.REJECTED][_readings_columns(f)],
                                            out / f"rejected_rows_{p}.csv")
        for name, df in (("issues", res.issues), ("duplicates", res.duplicates), ("conflicts", res.conflicts),
                         ("register_segments", res.segments), ("limits", res.limits),
                         ("meter_days", res.meter_days), ("day_class", res.days), ("kpi", res.kpi)):
            if name == "register_segments" and (df is None or df.empty):
                continue
            counts[f"{name}_{p}"] = _csv(df, out / f"{name}_{p}.csv")
        from .kpi import headline  # local import keeps the module graph simple
        counts[f"kpi_headline_{p}"] = _csv(headline(res.kpi), out / f"kpi_headline_{p}.csv")
    counts["supply_resolution"] = _csv(result.supply_resolution, out / "supply_resolution.csv")
    if result.reconciliation is not None:
        counts["reconciliation"] = _csv(result.reconciliation, out / "reconciliation.csv")
    for name, df in (extra or {}).items():
        counts[name] = _csv(df, out / f"{name}.csv")

    if excel:
        write_summary_excel(result, out / "summary.xlsx", extra)
        counts["summary.xlsx"] = 1

    settings_blob = json.dumps(_settings_dict(settings), sort_keys=True).encode("utf-8")
    manifest = {
        "tool": "ami-data-quality",
        "version": __version__,
        "settings_sha256": hashlib.sha256(settings_blob).hexdigest(),
        "settings": _settings_dict(settings),
        "inputs": {k: [{"file": Path(p).name, "sha256": sha256_file(p)} for p in v] for k, v in inputs.items()},
        "row_counts": counts,
        **(run_info or {}),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return manifest


def write_summary_excel(result: BatchResult, path: Path, extra: dict[str, pd.DataFrame] | None = None) -> None:
    """Small human-oriented workbook: headline KPI, day classes and quality counts per profile."""
    from .kpi import headline

    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for prof, res in result.profiles.items():
            p = PROFILE_SHORT[prof.value]
            headline(res.kpi).to_excel(xl, sheet_name=f"{p[:12]}_headline", index=False)
            days = res.days.copy()
            if len(days):
                days["local_date"] = days["local_date"].dt.strftime("%Y-%m-%d")
            days.to_excel(xl, sheet_name=f"{p[:12]}_days", index=False)
            acc = res.frame[res.frame["row_status"] != codes.REJECTED]
            q_cols = [c for c in acc.columns if c.endswith("_q") and c != "ts_q"]
            quality = pd.DataFrame({c[:-2]: acc[c].value_counts() for c in q_cols}).fillna(0).astype(int)
            quality.index.name = "quality"
            quality.reset_index().to_excel(xl, sheet_name=f"{p[:12]}_quality", index=False)
        if result.supply_resolution is not None and len(result.supply_resolution):
            sr = result.supply_resolution
            sr[sr["n_candidates"] > 1].to_excel(xl, sheet_name="supply_ambiguity", index=False)
        for name, df in (extra or {}).items():
            df.to_excel(xl, sheet_name=name[:31], index=False)
