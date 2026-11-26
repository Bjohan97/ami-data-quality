"""Status and reason codes shared by every stage of the pipeline.

Codes are plain strings so that they can be written to CSV and read by humans. Multiple
reasons for the same row or variable are joined with ``REASON_SEP``.
"""

from __future__ import annotations

REASON_SEP = "|"

# --- row_status --------------------------------------------------------------
ACCEPTED = "ACCEPTED"      # row is mapped to a slot of the profile grid
REJECTED = "REJECTED"      # row cannot be used (bad timestamp, duplicate copy, ...)
UNSLOTTED = "UNSLOTTED"    # row is kept and reported, but lies outside the profile grid

# --- quality of a value (timestamp or measured variable) ---------------------
VALID = "VALID"
VALID_WITH_WARNING = "VALID_WITH_WARNING"
SUSPECT = "SUSPECT"
INVALID = "INVALID"

# --- row-scope reasons (time / identity) ------------------------------------
DATE_INVALID = "DATE_INVALID"
NONEXISTENT_LOCAL_TIME = "NONEXISTENT_LOCAL_TIME"
AMBIGUOUS_LOCAL_TIME = "AMBIGUOUS_LOCAL_TIME"
OFF_GRID = "OFF_GRID"
OUT_OF_WINDOW = "OUT_OF_WINDOW"
SUBHOURLY_IN_HOURLY_PROFILE = "SUBHOURLY_IN_HOURLY_PROFILE"
METER_ID_MISSING = "METER_ID_MISSING"
SERIES_FILTERED = "SERIES_FILTERED"

# --- duplicates ----------------------------------------------------------------
DUP_EXACT = "DUP_EXACT"                        # rejected copy of an identical row
DUP_METADATA = "DUP_METADATA"                  # rejected row: same measurements, other metadata
DUP_METADATA_CONFLICT = "DUP_METADATA_CONFLICT"  # kept row whose group differed only in metadata
DUP_VALUE_CONFLICT = "DUP_VALUE_CONFLICT"      # rows whose measurements differ (resolved in stage 4)

DUP_TYPE_EXACT = "EXACT"
DUP_TYPE_METADATA = "METADATA"
DUP_TYPE_VALUE = "VALUE"

# --- supply-identifier resolution ----------------------------------------------
SUPPLY_UNIQUE = "SUPPLY_UNIQUE"
SUPPLY_RESOLVED = "SUPPLY_RESOLVED"
SUPPLY_AMBIGUOUS = "SUPPLY_AMBIGUOUS"
METHOD_UNIQUE = "UNIQUE"
METHOD_MASTER_DATA = "MASTER_DATA"
METHOD_CROSS_PROFILE = "CROSS_PROFILE"
METHOD_NONE = "NONE"


def add_reason(existing: str, reason: str) -> str:
    """Append ``reason`` to a REASON_SEP-joined list, without duplicates."""
    if not existing:
        return reason
    parts = existing.split(REASON_SEP)
    return existing if reason in parts else existing + REASON_SEP + reason
