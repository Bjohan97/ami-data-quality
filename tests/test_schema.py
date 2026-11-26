"""Column mapping (matrix section A: SCH-*) and configuration validation."""

from pathlib import Path

import pandas as pd
import pytest

from ami_dq.schema import ConfigError, Profile, apply_schema, load_column_map

from conftest import INTERVAL

EXAMPLE_MAP = Path(__file__).resolve().parents[1] / "config" / "column_map.example.toml"


def _raw(**cols):
    base = {"src_file": ["f.csv"], "src_row": [1]}
    base.update({k: [v] for k, v in cols.items()})
    return pd.DataFrame(base)


def test_SCH_01_missing_mapped_column_is_a_config_error():
    df = _raw(meter_serial="MTR-0001", active_import_kwh="0.1")      # no interval_start
    with pytest.raises(ConfigError) as exc:
        apply_schema(df, INTERVAL)
    assert exc.value.code == "CONFIG_MISSING_COLUMN"


def test_apply_schema_renames_and_normalises():
    df = _raw(meter_serial="  mtr-0001 ", interval_start="04/01/2026 00:00", active_import_kwh="0.1", extra="x")
    out = apply_schema(df, INTERVAL)
    assert list(out.columns) == ["src_file", "src_row", "meter_id", "ts", "kwh_import"]
    assert out.loc[0, "meter_id"] == "MTR-0001"
    assert out.attrs["unmapped_columns"] == ["extra"]
    assert out.attrs["profile"] == "interval_profile"


def test_supply_id_is_kept_verbatim():
    from dataclasses import replace

    schema = replace(INTERVAL, columns={**INTERVAL.columns, "supply_id": "service_point"})
    df = _raw(meter_serial="MTR-0001", interval_start="04/01/2026 00:00", active_import_kwh="0.1",
              service_point="0000012345")
    out = apply_schema(df, schema)
    assert out.loc[0, "supply_id_raw"] == "0000012345"


def test_example_column_map_loads():
    schemas = load_column_map(EXAMPLE_MAP)
    assert set(schemas) == {Profile.INTERVAL, Profile.REGISTER, Profile.INSTRUMENTATION}
    assert schemas[Profile.INTERVAL].step_minutes == 15
    assert schemas[Profile.REGISTER].step_minutes is None
    assert schemas[Profile.INSTRUMENTATION].step_minutes == 60
    assert "kwh_import" in schemas[Profile.INTERVAL].measured


@pytest.mark.parametrize(
    "toml_text, code",
    [
        ('[unknown_profile]\ndate_format="%d"\n[unknown_profile.columns]\nmeter_id="a"\nts="b"\n',
         "CONFIG_UNKNOWN_PROFILE"),
        ('[interval_profile]\n[interval_profile.columns]\nmeter_id="a"\nts="b"\nkwh_import="c"\n',
         "CONFIG_INVALID"),                                             # no date_format
        ('[interval_profile]\ndate_format="%d"\ncolumns="x"\n', "CONFIG_INVALID"),   # columns not a table
        ('[interval_profile]\ndate_format="%d"\n[interval_profile.columns]\nmeter_id="a"\nts="b"\nfoo="c"\n',
         "CONFIG_INVALID"),                                             # unknown canonical name
        ('[interval_profile]\ndate_format="%d"\n[interval_profile.columns]\nmeter_id="a"\nkwh_import="c"\n',
         "CONFIG_INVALID"),                                             # ts not mapped
        ('[interval_profile]\ndate_format="%d"\n[interval_profile.columns]\nmeter_id="a"\nts="b"\n',
         "CONFIG_INVALID"),                                             # no measured variable
        ('[interval_profile]\ndate_format="%d"\n[interval_profile.columns]\nmeter_id="a"\nts="a"\nkwh_import="c"\n',
         "CONFIG_INVALID"),                                             # source mapped twice
        ('[interval_profile]\ndate_format="%d"\nstep_minutes=7\n[interval_profile.columns]\nmeter_id="a"\nts="b"\nkwh_import="c"\n',
         "CONFIG_INVALID"),                                             # step does not divide a day
    ],
    ids=["unknown-profile", "no-date-format", "columns-not-table", "unknown-canonical",
         "ts-missing", "no-measured", "duplicate-source", "bad-step"],
)
def test_invalid_column_maps(tmp_path, toml_text, code):
    p = tmp_path / "map.toml"
    p.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_column_map(p)
    assert exc.value.code == code
