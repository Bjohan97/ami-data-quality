"""Per-variable value and quality columns.

For every measured variable ``v`` of a profile, ``init_variables`` produces:

``v_raw``      the text exactly as read (never modified afterwards)
``v``          the numeric value (float); empty when the value is not usable
``v_q``        quality: VALID / VALID_WITH_WARNING / SUSPECT / INVALID / NULL / NOT_SUPPORTED / CONFLICT
``v_reasons``  REASON_SEP-joined rule codes

Later stages only ever *worsen* or annotate ``v_q``; ``set_quality`` enforces that order so a
rule cannot accidentally upgrade a value that another rule invalidated.
"""

from __future__ import annotations

import pandas as pd

from . import codes
from .schema import ProfileSchema

# Severity order used to combine results (higher = worse). NULL / NOT_SUPPORTED / CONFLICT
# describe a missing usable value and are never overwritten by an ordinary rule.
_SEVERITY = {
    codes.VALID: 0,
    codes.VALID_WITH_WARNING: 1,
    codes.SUSPECT: 2,
    codes.INVALID: 3,
    codes.CONFLICT: 4,
    codes.NOT_SUPPORTED: 5,
    codes.NULL: 6,
}
USABLE = (codes.VALID, codes.VALID_WITH_WARNING)


def init_variables(df: pd.DataFrame, schema: ProfileSchema, decimal: str = ".") -> pd.DataFrame:
    out = df.copy()
    for v in schema.measured:
        if v not in out.columns:
            continue
        raw = out[v].astype("string")
        text = raw.str.strip()
        if decimal != ".":
            text = text.str.replace(decimal, ".", regex=False)
        num = pd.to_numeric(text, errors="coerce")
        missing = text.isna() | (text == "")
        q = pd.Series(codes.VALID, index=out.index, dtype=object)
        reasons = pd.Series("", index=out.index, dtype=object)
        q[missing] = codes.NULL
        bad = ~missing & num.isna()
        q[bad] = codes.INVALID
        reasons[bad] = codes.NOT_NUMERIC
        out[f"{v}_raw"] = raw
        out[v] = num.astype("float64")
        out[f"{v}_q"] = q
        out[f"{v}_reasons"] = reasons
    return out


def set_quality(df: pd.DataFrame, idx, var: str, quality: str, reason: str, *, clear_value: bool = False,
                force: bool = False) -> None:
    """Apply ``quality`` (and ``reason``) to rows ``idx`` of variable ``var``, in place.

    The quality only changes if it is worse than the current one (or ``force=True``, used by
    conflict resolution to replace CONFLICT by the decision). The reason is always recorded.
    ``clear_value`` empties the numeric value (e.g. invalid or unresolved).
    """
    idx = pd.Index(idx)
    if len(idx) == 0:
        return
    cur = df.loc[idx, f"{var}_q"]
    if force:
        df.loc[idx, f"{var}_q"] = quality
    else:
        worse = cur.map(_SEVERITY) < _SEVERITY[quality]
        df.loc[worse[worse].index, f"{var}_q"] = quality
    df.loc[idx, f"{var}_reasons"] = df.loc[idx, f"{var}_reasons"].map(lambda r: codes.add_reason(r, reason))
    if clear_value:
        df.loc[idx, var] = float("nan")
