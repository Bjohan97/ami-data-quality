"""Benchmark on SYNTHETIC data of realistic size (the only benchmark published in the README).

    python tools/benchmark_synthetic.py --meters 1300 --days 7 --reps 3

Generates the dataset in a temporary folder, then times, per profile:
  B  read + time grid + duplicates
  C  full validation up to the KPI
and prints a Markdown table. No real data is used.
"""
import argparse
import gc
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ami_dq.config import load_installation  # noqa: E402
from ami_dq.dedup import deduplicate  # noqa: E402
from ami_dq.pipeline import load_profile, process_profile  # noqa: E402
from ami_dq.schema import Profile, load_column_map  # noqa: E402
from ami_dq.synthetic import generate  # noqa: E402


def timed(fn, reps):
    out = []
    for _ in range(reps):
        gc.collect()
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return statistics.median(out), min(out), max(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meters", type=int, default=1300)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    s = load_installation(ROOT / "config/installation.example.toml")
    cm = load_column_map(ROOT / "config/column_map.example.toml")
    with tempfile.TemporaryDirectory() as tmp:
        t = time.perf_counter()
        info = generate(tmp, a.meters, a.days)
        print(f"synthetic dataset: {info} (generated in {time.perf_counter() - t:.1f}s)")
        files = {Profile.INTERVAL: "interval_profile.csv", Profile.REGISTER: "register_profile.csv",
                 Profile.INSTRUMENTATION: "instrumentation_profile.csv"}
        print(f"\nPython {platform.python_version()}, pandas {pd.__version__}, {os.cpu_count()} logical CPUs, "
              f"{platform.system()} {platform.machine()}; median of {a.reps} runs (min-max)\n")
        print("| Profile | Rows | Read + grid + duplicates | Full validation up to the KPI |")
        print("|---|---:|---:|---:|")
        for prof, name in files.items():
            path = Path(tmp) / name
            rows = sum(1 for _ in open(path, encoding="utf-8")) - 1
            b = timed(lambda: deduplicate(load_profile(path, cm[prof], s), cm[prof]), a.reps)
            c = timed(lambda: process_profile(load_profile(path, cm[prof], s), cm[prof], s), a.reps)
            print(f"| {prof.value} | {rows:,} | {b[0]:.2f} s ({b[1]:.2f}-{b[2]:.2f}) | {c[0]:.2f} s ({c[1]:.2f}-{c[2]:.2f}) |")


if __name__ == "__main__":
    main()
