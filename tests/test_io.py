"""Rule F1 — robust reading (matrix section A: IO-*)."""

import pytest

from ami_dq.io import ExportFormatError, read_export


def test_IO_01_utf8_bom_header_is_clean(write_file):
    p = write_file("bom.csv", "meter;interval_start\nMTR-0001;04/01/2026 00:00\n", encoding="utf-8-sig")
    df = read_export(p)
    assert list(df.columns) == ["src_file", "src_row", "meter", "interval_start"]
    assert df.attrs["encoding"] == "utf-8-sig"


def test_IO_02_trailing_separator_adds_no_column(write_file):
    p = write_file("trail.csv", "meter;reading_date;\nMTR-0001;21/12/2025;\nMTR-0002;21/12/2025;\n")
    df = read_export(p)
    assert list(df.columns) == ["src_file", "src_row", "meter", "reading_date"]
    assert df.attrs["dropped_empty_columns"] == 1


def test_IO_03_latin1_fallback(write_file):
    p = write_file("latin.csv", "meter;medición\nMTR-0001;1.5\n", encoding="latin-1")
    df = read_export(p)
    assert "medición" in df.columns
    assert df.attrs["encoding"] == "latin-1"


def test_values_stay_text_and_only_empty_is_missing(write_file):
    p = write_file("text.csv", "meter;value;flag\nMTR-0001;0012.50;NA\nMTR-0002;;x\n")
    df = read_export(p)
    assert df.loc[0, "value"] == "0012.50"      # no numeric conversion, leading zeros kept
    assert df.loc[0, "flag"] == "NA"            # "NA" is text, not missing
    assert df["value"].isna().tolist() == [False, True]


def test_provenance_columns(write_file):
    p = write_file("prov.csv", "meter;v\nA;1\nB;2\nC;3\n")
    df = read_export(p)
    assert df["src_file"].unique().tolist() == ["prov.csv"]   # file name only, no directory
    assert df["src_row"].tolist() == [1, 2, 3]


def test_wrong_separator_is_reported(write_file):
    p = write_file("comma.csv", "meter,v\nA,1\n")
    with pytest.raises(ExportFormatError):
        read_export(p, sep=";")


def test_no_working_encoding_is_reported(write_file):
    p = write_file("bad.csv", "meter;v\nA;\xe9\n", encoding="latin-1")
    with pytest.raises(ExportFormatError):
        read_export(p, encodings=("utf-8",))
