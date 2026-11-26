"""Per-variable value/quality columns. Synthetic data only."""

import numpy as np
import pandas as pd

from ami_dq import codes
from ami_dq.variables import init_variables, set_quality

from conftest import INTERVAL


def frame(values):
    return pd.DataFrame({"meter_id": "MTR-0001", "ts": "05/01/2026 10:15", "kwh_import": values})


def test_init_creates_raw_value_quality_and_reasons():
    out = init_variables(frame(["0.120", " 0.5 ", None, "abc", ""]), INTERVAL)
    assert out["kwh_import_raw"].tolist()[:2] == ["0.120", " 0.5 "]        # raw text untouched
    assert out["kwh_import"].tolist()[:2] == [0.12, 0.5]
    assert out["kwh_import_q"].tolist() == [codes.VALID, codes.VALID, codes.NULL, codes.INVALID, codes.NULL]
    assert out["kwh_import_reasons"].tolist()[3] == codes.NOT_NUMERIC
    assert np.isnan(out["kwh_import"].iloc[3])


def test_decimal_comma():
    out = init_variables(frame(["0,120"]), INTERVAL, decimal=",")
    assert out["kwh_import"].iloc[0] == 0.12


def test_variables_absent_from_the_frame_are_skipped():
    out = init_variables(pd.DataFrame({"meter_id": ["MTR-0001"], "ts": ["x"]}), INTERVAL)
    assert "kwh_import_q" not in out.columns


def test_set_quality_only_worsens_unless_forced():
    out = init_variables(frame(["1", "2"]), INTERVAL)
    set_quality(out, [0], "kwh_import", codes.INVALID, "R1")
    set_quality(out, [0], "kwh_import", codes.VALID_WITH_WARNING, "R2")      # must not upgrade
    assert out.loc[0, "kwh_import_q"] == codes.INVALID
    assert out.loc[0, "kwh_import_reasons"] == "R1|R2"                       # but the rule is traced
    set_quality(out, [1], "kwh_import", codes.CONFLICT, "C", clear_value=True)
    set_quality(out, [1], "kwh_import", codes.VALID_WITH_WARNING, "DECIDED", force=True)
    assert out.loc[1, "kwh_import_q"] == codes.VALID_WITH_WARNING and np.isnan(out.loc[1, "kwh_import"])
    set_quality(out, [], "kwh_import", codes.INVALID, "noop")                # empty index is a no-op
