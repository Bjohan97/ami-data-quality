"""Shared helpers. Every value used in the tests is synthetic."""

from __future__ import annotations

import pandas as pd
import pytest

from ami_dq.schema import Profile, ProfileSchema

INTERVAL = ProfileSchema(
    profile=Profile.INTERVAL,
    date_format="%d/%m/%Y %H:%M",
    step_minutes=15,
    columns={"meter_id": "meter_serial", "ts": "interval_start", "kwh_import": "active_import_kwh"},
)
INSTRUMENTATION = ProfileSchema(
    profile=Profile.INSTRUMENTATION,
    date_format="%d/%m/%Y %H:%M",
    step_minutes=60,
    columns={"meter_id": "meter_serial", "ts": "sample_time", "current_l1": "current_l1_a"},
)
REGISTER = ProfileSchema(
    profile=Profile.REGISTER,
    date_format="%d/%m/%Y",
    step_minutes=None,
    columns={"meter_id": "meter_serial", "ts": "reading_date", "kwh_total": "import_total_kwh"},
)


def rows(ts_values, meter="MTR-0001", value="0.120", value_col="kwh_import"):
    """Canonical DataFrame (as produced by apply_schema) with one row per timestamp."""
    n = len(ts_values)
    return pd.DataFrame(
        {
            "src_file": ["synthetic.csv"] * n,
            "src_row": range(1, n + 1),
            "meter_id": [meter] * n if isinstance(meter, str) else list(meter),
            "ts": list(ts_values),
            value_col: [value] * n if isinstance(value, str) else list(value),
        }
    )


@pytest.fixture
def write_file(tmp_path):
    def _write(name: str, text: str, encoding: str = "utf-8") -> str:
        p = tmp_path / name
        p.write_bytes(text.encode(encoding))
        return str(p)

    return _write
