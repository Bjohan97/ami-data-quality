"""End-to-end pipeline on small synthetic files written to a temporary folder."""

from pathlib import Path

import pandas as pd

from ami_dq import codes
from ami_dq.config import InstallationDefaults, Settings
from ami_dq.pipeline import process_batch
from ami_dq.schema import Profile, load_column_map

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = load_column_map(ROOT / "config" / "column_map.example.toml")


def write(tmp_path, name, header, rows):
    p = tmp_path / name
    p.write_text(";".join(header) + "\n" + "\n".join(";".join(r) for r in rows) + "\n", encoding="utf-8")
    return p


def synthetic_files(tmp_path):
    interval = [["MTR-0001", "S-1", f"05/01/2026 {s // 4:02d}:{s % 4 * 15:02d}", "0", "0.025"] for s in range(96)]
    interval += [["MTR-0001", "S-1", f"06/01/2026 {s // 4:02d}:{s % 4 * 15:02d}", "0", "0.025"] for s in range(96)]
    register = [["MTR-0001", "S-0000001", "05/01/2026", "0", "1000.000"],
                ["MTR-0001", "S-0000001", "06/01/2026", "0", "1002.400"],      # 2.4 kWh ~ interval 2.4
                ["MTR-0001", "S-0000001", "07/01/2026", "0", "1004.800"],
                ["MTR-0001", "S-9", "07/01/2026", "0", "1004.800"]]              # metadata duplicate
    instr = [["MTR-0001", "S-1", f"05/01/2026 {h:02d}:00", "0", "1.2", "", "", "225", "", "", "60.0", "0.95", "1", "1"]
             for h in range(24)]
    return {
        Profile.INTERVAL: write(tmp_path, "interval.csv", ["meter_serial", "service_point", "interval_start",
                                                            "status_code", "active_import_kwh"], interval),
        Profile.REGISTER: write(tmp_path, "register.csv", ["meter_serial", "service_point", "reading_date",
                                                            "status_code", "import_total_kwh"], register),
        Profile.INSTRUMENTATION: write(tmp_path, "instr.csv", [
            "meter_serial", "service_point", "sample_time", "status_code", "current_l1_a", "current_l2_a",
            "current_l3_a", "voltage_l1_v", "voltage_l2_v", "voltage_l3_v", "frequency_hz", "power_factor_a",
            "power_factor_b", "relay_state"], instr),
    }


def schemas_for(files):
    """Restrict the example column map to the columns present in the synthetic files."""
    from dataclasses import replace

    out = {}
    for p, path in files.items():
        header = path.read_text(encoding="utf-8").splitlines()[0].split(";")
        s = SCHEMAS[p]
        out[p] = replace(s, columns={k: v for k, v in s.columns.items() if v in header})
    return out


def test_batch_end_to_end(tmp_path):
    files = synthetic_files(tmp_path)
    res = process_batch(files, schemas_for(files), Settings())
    assert set(res.profiles) == {Profile.INTERVAL, Profile.REGISTER, Profile.INSTRUMENTATION}
    k = res.profiles[Profile.INTERVAL].kpi
    assert k["read_equiv"].tolist() == [1.0, 1.0]
    # supply: register shows S-1 (zero-padded) and S-9 -> S-1 confirmed by the other profiles
    sup = res.supply_resolution.set_index("meter_id").loc["MTR-0001"]
    assert (sup.supply_id_selected, sup.selection_method) == ("S-1", codes.METHOD_CROSS_PROFILE)
    # reconciliation of 05/01 and 06/01 (2.4 kWh both)
    rec = res.reconciliation
    assert rec["status"].tolist() == ["OK", "OK"]
    reg = res.profiles[Profile.REGISTER].frame
    assert (reg.row_status == codes.ACCEPTED).sum() == 3
    instr = res.profiles[Profile.INSTRUMENTATION]
    assert set(instr.frame["voltage_l2_q"]) == {codes.NOT_SUPPORTED}


def test_batch_with_phase_inference_and_single_profile(tmp_path):
    files = synthetic_files(tmp_path)
    s = Settings(defaults=InstallationDefaults(phases=1, i_max_a=60, infer_phases_from_instrumentation=True))
    res = process_batch(files, schemas_for(files), s)
    assert res.profiles[Profile.INTERVAL].limits.iloc[0].limits_source == "DEFAULT"
    only = {Profile.REGISTER: files[Profile.REGISTER]}
    res2 = process_batch(only, schemas_for(only), Settings())
    assert res2.reconciliation is None and list(res2.profiles) == [Profile.REGISTER]


def test_series_prefix_in_batch(tmp_path):
    files = synthetic_files(tmp_path)
    res = process_batch({Profile.INTERVAL: files[Profile.INTERVAL]}, schemas_for(files), Settings(),
                        series_prefix="XYZ")
    f = res.profiles[Profile.INTERVAL].frame
    assert (f.row_status == codes.REJECTED).all() and res.profiles[Profile.INTERVAL].kpi.empty
