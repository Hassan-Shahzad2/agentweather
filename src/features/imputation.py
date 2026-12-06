"""Causal imputation of the target metrics (only past or same-hour data is ever used).

Why causal: a live forecast never knows the future, so training data must not either.
Interpolating between the hour before and the hour after a gap would leak the future.

Order of rules per metric (details and reasons in docs/imputation.md):
  0. Impossible values (e.g. humidity 120 %, negative rain) are turned into gaps first.
  1. gap of 3 hours or less          -> last known value            (fill = "ffill")
  2. longer gap                      -> same hour on the previous day (fill = "prev_day")
  3. still empty                     -> second source, same hour    (fill = "secondary")
  4. still empty                     -> last known value, any age    (fill = "ffill_long")
Precipitation: second source if it has a value, else 0 mm flagged "zero_assumed".
Wind direction: filled through its sine and cosine, never in raw degrees.
Every target gets <name>_imputed (True/False) and <name>_fill (rule used, "" if observed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = ["temp_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_ms", "wind_dir_deg", "aqi_us"]

VALID_RANGES = {
    "temp_c": (-30, 60), "humidity_pct": (0, 100), "precip_mm": (0, 300), "uv_index": (0, 20),
    "wind_speed_ms": (0, 75), "wind_dir_deg": (0, 360), "aqi_us": (0, 500),
}

SECONDARY = {
    "temp_c": "owm_temp_c", "humidity_pct": "owm_humidity_pct",
    "wind_speed_ms": "owm_wind_speed_ms", "aqi_us": "owm_us_aqi",
}

SHORT_GAP_HOURS = 3
MAX_PREV_DAY_STEPS = 30  # a gap can be bridged by at most 30 repeated days


def _gap_lengths(missing: pd.Series) -> pd.Series:
    """For every missing hour, the length of the gap it belongs to (0 for present hours)."""
    group = (~missing).cumsum()
    return missing.groupby(group).transform("sum").where(missing, 0)


def fill_series(s: pd.Series, secondary: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """Apply rules 1-4 to one hourly series. Returns (filled values, rule used per hour)."""
    s = s.astype(float).copy()
    rule = pd.Series("", index=s.index, dtype=object)
    missing = s.isna()

    short = missing & (_gap_lengths(missing) <= SHORT_GAP_HOURS)
    last_known = s.ffill()
    short &= last_known.notna()  # a gap at the very start has no past to copy
    s[short], rule[short] = last_known[short], "ffill"

    for _ in range(MAX_PREV_DAY_STEPS):
        prev = s.shift(24)  # positional shift is safe: the index is a full hourly range
        m = s.isna() & prev.notna()
        if not m.any():
            break
        s[m], rule[m] = prev[m], "prev_day"

    if secondary is not None:
        m = s.isna() & secondary.notna()
        s[m], rule[m] = secondary[m].astype(float), "secondary"

    m = s.isna()
    s = s.ffill()
    rule[m & s.notna()] = "ffill_long"
    return s, rule


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the fused hourly table with all target metrics filled and flagged."""
    out = df.copy()
    invalid = {}
    for col in TARGETS:
        if col not in out:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        lo, hi = VALID_RANGES[col]
        bad = (out[col] < lo) | (out[col] > hi)
        invalid[col] = int(bad.sum())
        out.loc[bad, col] = np.nan
        out[f"{col}_imputed"] = out[col].isna()

    for col in ["temp_c", "humidity_pct", "uv_index", "wind_speed_ms", "aqi_us"]:
        sec = out[SECONDARY[col]] if SECONDARY.get(col) in out else None
        out[col], out[f"{col}_fill"] = fill_series(out[col], sec)

    # Precipitation: a gap is only "no rain" if the second source says so.
    p = out["precip_mm"].copy()
    rule = pd.Series("", index=out.index, dtype=object)
    if "owm_rain_mm" in out:
        m = p.isna() & out["owm_rain_mm"].notna()
        p[m], rule[m] = out.loc[m, "owm_rain_mm"].astype(float), "secondary"
    m = p.isna()
    p[m], rule[m] = 0.0, "zero_assumed"
    out["precip_mm"], out["precip_mm_fill"] = p, rule

    # Wind direction through sine and cosine (359° and 1° are neighbours).
    rad = np.deg2rad(out["wind_dir_deg"])
    sec_rad = np.deg2rad(pd.to_numeric(out["owm_wind_dir_deg"], errors="coerce")) if "owm_wind_dir_deg" in out else None
    sin, rule = fill_series(np.sin(rad), np.sin(sec_rad) if sec_rad is not None else None)
    cos, _ = fill_series(np.cos(rad), np.cos(sec_rad) if sec_rad is not None else None)
    filled_deg = np.rad2deg(np.arctan2(sin, cos)) % 360
    out["wind_dir_deg"] = out["wind_dir_deg"].where(out["wind_dir_deg"].notna(), filled_deg)
    out["wind_dir_sin"], out["wind_dir_cos"], out["wind_dir_deg_fill"] = sin, cos, rule

    out.attrs["invalid_counts"] = invalid
    return out


def imputation_report(df: pd.DataFrame) -> pd.DataFrame:
    """How many hours of each target were filled, and by which rule."""
    rows = []
    for col in TARGETS:
        fills = df[f"{col}_fill"].replace("", "observed").value_counts()
        rows.append({"metric": col, **fills.to_dict(), "still_missing": int(df[col].isna().sum())})
    return pd.DataFrame(rows).fillna(0).set_index("metric").astype(int)
