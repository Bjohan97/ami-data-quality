"""Row-scope rules that are not about time (time rules live in ``ami_dq.timegrid``).

A row-scope rule affects every variable of the row: the row is REJECTED and kept in the
rejected-rows report.
"""

from __future__ import annotations

import pandas as pd

from .. import codes


def filter_series_prefix(df: pd.DataFrame, prefix: str | None) -> pd.DataFrame:
    """Reject accepted rows whose ``meter_id`` does not start with ``prefix``.

    Disabled when ``prefix`` is empty or None. Used to reproduce the legacy KPI, which only
    kept one manufacturer's serial format; the new mode keeps every meter by default.
    """
    out = df.copy()
    if not prefix:
        return out
    hit = (out["row_status"] == codes.ACCEPTED) & ~out["meter_id"].fillna("").str.startswith(prefix.upper())
    out.loc[hit, "row_status"] = codes.REJECTED
    out.loc[hit, "row_reasons"] = out.loc[hit, "row_reasons"].map(lambda r: codes.add_reason(r, codes.SERIES_FILTERED))
    out.loc[hit, "slot_index"] = pd.NA
    return out
