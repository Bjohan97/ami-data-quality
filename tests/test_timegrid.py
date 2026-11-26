"""Timestamps, time zones and slot grid (matrix section A: DAT-*, TZ-*). Synthetic data only."""

import pandas as pd
import pytest

from ami_dq import codes
from ami_dq.schema import ConfigError
from ami_dq.timegrid import Window, assign_time, expected_slots

from conftest import INSTRUMENTATION, INTERVAL, REGISTER, rows

LIMA, MADRID, BERLIN = "America/Lima", "Europe/Madrid", "Europe/Berlin"


def one(ts, schema=INTERVAL, tz=LIMA, **kw):
    value_col = schema.measured[0]
    return assign_time(rows([ts], value_col=value_col), schema, tz, **kw).iloc[0]


# --- DAT: parsing and grid -----------------------------------------------------

def test_DAT_01_impossible_date_is_rejected():
    r = one("31/02/2026 10:00")
    assert (r.row_status, r.row_reasons, r.ts_q) == (codes.REJECTED, codes.DATE_INVALID, codes.INVALID)


def test_DAT_02_day_with_and_without_leading_zero_are_the_same_instant():
    out = assign_time(rows(["4/01/2026 00:15", "04/01/2026 00:15"]), INTERVAL, LIMA)
    assert out["ts_local"].nunique() == 1
    assert out["row_status"].eq(codes.ACCEPTED).all()
    assert out["slot_index"].tolist() == [1, 1]


def test_DAT_03_month_day_order_is_not_reinterpreted():
    r = one("01/13/2026 10:00")
    assert (r.row_status, r.row_reasons) == (codes.REJECTED, codes.DATE_INVALID)


def test_DAT_04_off_grid_timestamp_is_rejected():
    r = one("05/01/2026 10:07")
    assert (r.row_status, r.row_reasons) == (codes.REJECTED, codes.OFF_GRID)
    assert pd.isna(r.slot_index)


def test_DAT_05_year_comes_from_the_data_not_from_the_file_name():
    df = rows(["21/12/2025 00:00"])
    df["src_file"] = "export_21-12.csv"
    r = assign_time(df, INTERVAL, LIMA).iloc[0]
    assert r.ts_local == pd.Timestamp("2025-12-21 00:00")
    assert r.row_status == codes.ACCEPTED


def test_DAT_06_rows_outside_the_window_are_rejected():
    w = Window(start=pd.Timestamp("2026-01-04"), end=pd.Timestamp("2026-01-09"))
    out = assign_time(rows(["04/01/2026 00:00", "08/01/2026 23:45", "10/01/2026 00:00"]), INTERVAL, LIMA, window=w)
    assert out["row_status"].tolist() == [codes.ACCEPTED, codes.ACCEPTED, codes.REJECTED]
    assert out["row_reasons"].iloc[2] == codes.OUT_OF_WINDOW
    assert pd.isna(out["slot_index"].iloc[2])


@pytest.mark.parametrize(
    "window, expected",
    [
        (Window(start=pd.Timestamp("2026-01-05")), [codes.REJECTED, codes.ACCEPTED]),
        (Window(end=pd.Timestamp("2026-01-05")), [codes.ACCEPTED, codes.REJECTED]),
        (Window(), [codes.ACCEPTED, codes.ACCEPTED]),
    ],
    ids=["start-only", "end-only", "open"],
)
def test_DAT_06b_half_open_windows(window, expected):
    out = assign_time(rows(["04/01/2026 12:00", "05/01/2026 12:00"]), INTERVAL, LIMA, window=window)
    assert out["row_status"].tolist() == expected


def test_DAT_07_subhourly_row_in_hourly_profile_is_kept_unslotted():
    out = assign_time(rows(["05/01/2026 10:00", "05/01/2026 10:15", "05/01/2026 10:07"],
                           value_col="current_l1"), INSTRUMENTATION, LIMA)
    assert out["row_status"].tolist() == [codes.ACCEPTED, codes.UNSLOTTED, codes.REJECTED]
    assert out["row_reasons"].tolist() == ["", codes.SUBHOURLY_IN_HOURLY_PROFILE, codes.OFF_GRID]
    assert out["slot_index"].iloc[0] == 10
    assert pd.isna(out["slot_index"].iloc[1])


def test_seconds_are_not_accepted_by_a_minute_format():
    r = one("05/01/2026 10:15:30")
    assert r.row_reasons == codes.DATE_INVALID


def test_missing_meter_id_is_rejected():
    df = rows(["05/01/2026 10:00", "05/01/2026 10:15"], meter=["", None])
    out = assign_time(df, INTERVAL, LIMA)
    assert out["row_reasons"].eq(codes.METER_ID_MISSING).all()


def test_register_profile_one_slot_per_day():
    out = assign_time(rows(["21/12/2025", "22/12/2025"], value_col="kwh_total"), REGISTER, LIMA)
    assert out["slot_index"].tolist() == [0, 0]
    assert out["expected_slots"].tolist() == [1, 1]
    assert out["local_date"].tolist() == [pd.Timestamp("2025-12-21"), pd.Timestamp("2025-12-22")]


# --- TZ: expected slots and daylight saving -----------------------------------

@pytest.mark.parametrize(
    "tz, day, n15, n60",
    [
        (LIMA, "2026-06-15", 96, 24),        # TZ-01
        (LIMA, "2026-03-29", 96, 24),        # Lima has no DST
        (LIMA, "2026-10-25", 96, 24),
        (MADRID, "2026-03-29", 92, 23),      # TZ-02
        (MADRID, "2026-10-25", 100, 25),     # TZ-03
        (MADRID, "2026-06-15", 96, 24),
        (BERLIN, "2026-03-29", 92, 23),      # TZ-04
        (BERLIN, "2026-10-25", 100, 25),
    ],
    ids=["TZ-01-lima", "lima-mar", "lima-oct", "TZ-02-madrid-spring", "TZ-03-madrid-autumn",
         "madrid-summer", "TZ-04-berlin-spring", "TZ-04-berlin-autumn"],
)
def test_TZ_expected_slots(tz, day, n15, n60):
    assert expected_slots([day], tz, 15).tolist() == [n15]
    assert expected_slots([day], tz, 60).tolist() == [n60]
    assert expected_slots([day], tz, None).tolist() == [1]


def test_TZ_05_nonexistent_local_time_is_rejected():
    r = one("29/03/2026 02:15", tz=MADRID)
    assert (r.row_status, r.row_reasons) == (codes.REJECTED, codes.NONEXISTENT_LOCAL_TIME)


def test_TZ_06_repeated_local_hour_gives_two_distinct_slots():
    out = assign_time(rows(["25/10/2026 02:15", "25/10/2026 02:15"], value=["0.10", "0.11"]), INTERVAL, MADRID)
    assert out["row_status"].eq(codes.ACCEPTED).all()
    assert out["fold"].tolist() == [0, 1]
    # 02:15 daylight time is slot 9, 02:15 standard time is slot 13 (one hour later)
    assert out["slot_index"].tolist() == [9, 13]
    assert out["ts_q"].eq(codes.VALID_WITH_WARNING).all()
    assert out["row_reasons"].eq(codes.AMBIGUOUS_LOCAL_TIME).all()


def test_TZ_07_third_identical_row_shares_the_slot_of_the_first():
    out = assign_time(rows(["25/10/2026 02:15"] * 3, value=["0.10", "0.11", "0.10"]), INTERVAL, MADRID)
    assert out["fold"].tolist() == [0, 1, 0]
    # same slot as the first row -> de-duplication (stage 3) will see an exact duplicate
    assert out["slot_index"].iloc[2] == out["slot_index"].iloc[0]


def test_TZ_07b_third_different_row_goes_to_standard_time():
    out = assign_time(rows(["25/10/2026 02:15"] * 3, value=["0.10", "0.11", "0.12"]), INTERVAL, MADRID)
    assert out["fold"].tolist() == [0, 1, 1]


def test_TZ_08_full_spring_forward_day_has_92_distinct_slots():
    times = pd.date_range("2026-03-29 00:00", "2026-03-29 23:45", freq="15min")
    times = [t for t in times if not (t.hour == 2)]                    # 02:00-02:45 do not exist
    out = assign_time(rows([t.strftime("%d/%m/%Y %H:%M") for t in times]), INTERVAL, MADRID)
    assert len(out) == 92
    assert out["row_status"].eq(codes.ACCEPTED).all()
    assert sorted(out["slot_index"].tolist()) == list(range(92))
    assert out["expected_slots"].unique().tolist() == [92]


def test_TZ_08b_full_fall_back_day_has_100_distinct_slots():
    times = list(pd.date_range("2026-10-25 00:00", "2026-10-25 23:45", freq="15min"))
    times += [t for t in times if t.hour == 2]                         # 02:00-02:45 occur twice
    times.sort()
    out = assign_time(rows([t.strftime("%d/%m/%Y %H:%M") for t in times],
                           value=[str(i) for i in range(len(times))]), INTERVAL, MADRID)
    assert len(out) == 100
    assert sorted(out["slot_index"].tolist()) == list(range(100))
    assert out["expected_slots"].unique().tolist() == [100]


def test_TZ_09_no_conversion_to_utc():
    r = one("25/10/2026 12:00", tz=MADRID)
    assert r.ts_local == pd.Timestamp("2026-10-25 12:00")
    assert r.ts_local.tzinfo is None


def test_TZ_10_interval_beginning_convention():
    r = one("05/01/2026 23:45")
    assert r.local_date == pd.Timestamp("2026-01-05")
    assert r.slot_index == 95
    assert r.expected_slots == 96


def test_lima_full_day_has_96_slots_numbered_in_order():
    times = pd.date_range("2026-01-05 00:00", "2026-01-05 23:45", freq="15min")
    out = assign_time(rows([t.strftime("%d/%m/%Y %H:%M") for t in times]), INTERVAL, LIMA)
    assert out["slot_index"].tolist() == list(range(96))


def test_unknown_time_zone_is_a_config_error():
    with pytest.raises(ConfigError):
        one("05/01/2026 10:00", tz="Mars/Base")


def test_input_frame_is_not_modified():
    df = rows(["05/01/2026 10:00"])
    before = df.copy()
    assign_time(df, INTERVAL, LIMA)
    pd.testing.assert_frame_equal(df, before)
