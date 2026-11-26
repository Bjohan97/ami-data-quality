"""Installation settings and physical limits (matrix section E: LIM-*). Synthetic data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ami_dq.config import Settings, load_installation
from ami_dq.limits import infer_polyphase, load_meter_groups, load_meter_params, resolve_limits, to_register_limits
from ami_dq.schema import ConfigError

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_KNOWN = Settings(defaults=Settings().defaults.__class__(phases=1, i_max_a=60))


def params(rows):
    return pd.DataFrame(rows, columns=["key_type", "key", "phases", "u_nom_v", "i_max_a", "p_contracted_kw",
                                       "register_max_kwh"])


def test_example_installation_loads():
    s = load_installation(ROOT / "config" / "installation.example.toml")
    assert s.timezone == "America/Lima" and s.defaults.phases is None and s.registers.heuristic_tiebreak is False


def test_example_meter_files_load():
    p = load_meter_params(ROOT / "config" / "meter_params.example.csv")
    g = load_meter_groups(ROOT / "config" / "meter_groups.example.csv")
    assert set(p["key_type"]) == {"group", "meter_id", "supply_id"}
    assert g["meter_id"].tolist() == ["MTR-0001", "MTR-0002", "MTR-0003"]


def test_LIM_01_precedence_meter_over_supply_over_group_over_default():
    p = params([["meter_id", "MTR-0001", 3, None, None, None, None],
                ["supply_id", "S-1", 1, None, 80, None, None],
                ["group", "G1", 1, None, 40, 5, None]])
    g = pd.DataFrame({"meter_id": ["MTR-0001"], "group": ["G1"]})
    t = resolve_limits(["MTR-0001"], DEFAULTS_KNOWN, p, g, supply_of={"MTR-0001": "S-1"}).iloc[0]
    assert (t.phases, t.i_max_a, t.p_contracted_kw, t.u_nom_v) == (3, 80, 5, 220)
    assert t.limits_detail == ("phases=METER,u_nom_v=DEFAULT,i_max_a=SUPPLY,p_contracted_kw=GROUP,"
                               "register_max_kwh=NONE")
    assert t.limits_source == "DEFAULT"              # weakest of phases / u_nom / i_max
    assert t.p_max_kw == pytest.approx(3 * 220 * 1.10 * 80 / 1000)


def test_LIM_01b_all_from_meter():
    p = params([["meter_id", "MTR-0001", 1, 230, 60, None, None]])
    t = resolve_limits(["MTR-0001"], Settings(), p).iloc[0]
    assert t.limits_source == "METER" and t.p_max_kw == pytest.approx(230 * 1.10 * 60 / 1000)


def test_LIM_02_group_only():
    p = params([["group", "RES", 1, 220, 60, None, None]])
    g = pd.DataFrame({"meter_id": ["MTR-0002"], "group": ["RES"]})
    assert resolve_limits(["MTR-0002"], Settings(), p, g).iloc[0].limits_source == "GROUP"


def test_LIM_03_unknown_without_parameters():
    t = resolve_limits(["MTR-0009"], Settings()).iloc[0]
    assert t.limits_source == "UNKNOWN" and np.isnan(t.p_max_kw)
    rl = to_register_limits(resolve_limits(["MTR-0009"], Settings()), Settings())
    assert rl.p_max_kw == {"MTR-0009": 1000.0}        # absolute ceiling used for the jump rule


def test_LIM_12_limits_change_with_the_csv_not_the_code(tmp_path):
    for i_max, expected in ((60, 14.52), (100, 24.2)):
        f = tmp_path / f"p{i_max}.csv"
        f.write_text(f"key_type,key,phases,u_nom_v,i_max_a\nmeter_id,MTR-0001,1,220,{i_max}\n", encoding="utf-8")
        t = resolve_limits(["MTR-0001"], Settings(), load_meter_params(f)).iloc[0]
        assert t.p_max_kw == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    '[installation]\ntimezone = "Mars/Base"\n',
    '[installation]\nnominal_voltage_v = -220\n',
    '[defaults]\ni_max_a = -5\n',
    '[defaults]\nphases = 4\n',
    '[defaults]\ncontracted_margin = -0.1\n',
    '[defaults]\nunknown_key = 1\n',
    '[installation]\nfoo = 1\n',
    '[nonsense]\na = 1\n',
    '[quality]\nvoltage_band = 0\n',
    '[registers]\ntolerance_kwh = 0\n',
], ids=["tz", "voltage", "imax", "phases", "margin", "unknown-default", "unknown-installation",
        "unknown-section", "quality", "registers"])
def test_LIM_13_invalid_installation_is_rejected_at_start(tmp_path, text):
    f = tmp_path / "inst.toml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_installation(f)


@pytest.mark.parametrize("csv", [
    "key_type,key,i_max_a\nmeter_id,MTR-0001,-5\n",
    "key_type,key,i_max_a\nmeter_id,MTR-0001,abc\n",
    "key_type,key,phases\nmeter_id,MTR-0001,4\n",
    "key_type,key,i_max_a\nbuilding,B1,60\n",
    "key,i_max_a\nMTR-0001,60\n",
    "key_type,key,voltage\nmeter_id,MTR-0001,220\n",
    "key_type,key,i_max_a\nmeter_id,MTR-0001,60\nmeter_id,MTR-0001,80\n",
], ids=["negative", "text", "phases", "key-type", "no-key-type", "unknown-column", "duplicate"])
def test_LIM_13b_invalid_meter_params(tmp_path, csv):
    f = tmp_path / "p.csv"
    f.write_text(csv, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_meter_params(f)


def test_meter_groups_validation(tmp_path):
    f = tmp_path / "g.csv"
    f.write_text("meter,group\nMTR-0001,G\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_meter_groups(f)
    f.write_text("meter_id,group\nMTR-0001,G\nMTR-0001,H\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_meter_groups(f)


def test_LIM_14_phases_inferred_from_instrumentation():
    lp3 = pd.DataFrame({"meter_id": ["MTR-0001", "MTR-0002"], "voltage_l2": [225.0, np.nan], "voltage_l3": [np.nan, np.nan]})
    poly = infer_polyphase(lp3)
    assert poly == {"MTR-0001"}
    s = Settings(defaults=Settings().defaults.__class__(phases=1, i_max_a=60, infer_phases_from_instrumentation=True))
    t = resolve_limits(["MTR-0001", "MTR-0002"], s, polyphase=poly).set_index("meter_id")
    assert (t.loc["MTR-0001", "phases"], t.loc["MTR-0001", "limits_detail"].split(",")[0]) == (3, "phases=INFERRED")
    assert t.loc["MTR-0001", "limits_source"] == "DEFAULT"          # i_max still from defaults
    assert t.loc["MTR-0002", "phases"] == 1
    # a configured meter value beats the inference
    p = params([["meter_id", "MTR-0001", 1, None, None, None, None]])
    assert resolve_limits(["MTR-0001"], s, p, polyphase=poly).iloc[0].phases == 1


def test_infer_polyphase_without_data():
    assert infer_polyphase(None) == set()
    assert infer_polyphase(pd.DataFrame({"meter_id": ["A"], "voltage_l1": [220.0]})) == set()


def test_register_limits_carry_register_max():
    p = params([["meter_id", "MTR-0001", 1, 220, 60, None, 99999.999]])
    rl = to_register_limits(resolve_limits(["MTR-0001"], Settings(), p), Settings())
    assert rl.register_max_kwh == {"MTR-0001": 99999.999}
    assert rl.p_max_kw["MTR-0001"] == pytest.approx(14.52)
