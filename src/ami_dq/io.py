"""Robust reading of delimited meter exports.

Responsibilities (rule F1 of the design):
* try a list of encodings in order (UTF-8 with BOM, UTF-8, Latin-1);
* keep every value as text: numeric conversion belongs to the validation rules, so that the
  original value is always available;
* treat only empty cells as missing (strings such as "NA" are kept as text);
* drop trailing columns that have no header and no data (rows ending in a separator);
* record provenance: source file name (no directory, to avoid leaking local paths) and the
  1-based data-row number.

No business logic lives here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "latin-1")


class ExportFormatError(ValueError):
    """The file cannot be interpreted as a delimited export."""


def _is_unnamed(col: str) -> bool:
    c = str(col).strip()
    return c == "" or c.startswith("Unnamed:")


def read_export(
    path: str | Path,
    sep: str = ";",
    encodings: tuple[str, ...] = DEFAULT_ENCODINGS,
) -> pd.DataFrame:
    """Read a delimited export as text.

    Returns a DataFrame whose columns are the stripped original headers plus ``src_file``
    and ``src_row``. ``df.attrs["encoding"]`` holds the encoding that succeeded.

    Raises ``ExportFormatError`` if no encoding works or if the file yields a single column
    (almost always a wrong separator).
    """
    path = Path(path)
    last_error: Exception | None = None
    df = None
    used = None
    for enc in encodings:
        try:
            df = pd.read_csv(
                path,
                sep=sep,
                dtype=str,
                encoding=enc,
                keep_default_na=False,
                na_values=[""],
                skipinitialspace=False,
            )
            used = enc
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    if df is None:
        raise ExportFormatError(f"{path.name}: cannot decode with {encodings}: {last_error}")

    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]

    trailing = [c for c in df.columns if _is_unnamed(c) and df[c].isna().all()]
    df = df.drop(columns=trailing)

    if df.shape[1] < 2:
        raise ExportFormatError(f"{path.name}: only {df.shape[1]} column found with separator {sep!r}")

    df.insert(0, "src_row", range(1, len(df) + 1))
    df.insert(0, "src_file", path.name)
    df.attrs["encoding"] = used
    df.attrs["dropped_empty_columns"] = len(trailing)
    return df
