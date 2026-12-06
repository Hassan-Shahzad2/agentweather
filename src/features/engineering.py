"""Model features computed from the fused, imputed hourly table (one row per UTC hour).

Every feature at hour t uses only hours <= t (lags look back, rolling windows end at t),
so there is no look-ahead leakage. tests/test_engineering.py checks this.

Feature families (brief FP-4 and FP-5):
- time:    local hour, day of week, day of month, month, weekend flag, sine/cosine of hour,
           month and day of year
- lags:    value 1, 2, 3 and 24 hours ago
- change:  difference to 1, 3 and 24 hours ago (rate of change)
- rolling: mean and standard deviation over the last 3, 6 and 24 hours (incl. hour t)
- wind:    u (east-west) and v (north-south) components
- rain:    rainfall total over the last 3, 6 and 24 hours
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOCAL_TZ = "Asia/Karachi"  # UTC+5, no daylight saving; local hours match the daily cycle

# Metrics that get lag, change and rolling features.
DYNAMIC = ["temp_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_ms", "aqi_us",
           "pm2_5", "pm10", "pressure_hpa", "dew_point_c", "cloud_cover_pct"]
LAGS = (1, 2, 3, 24)
CHANGES = (1, 3, 24)
WINDOWS = (3, 6, 24)

# Hours of history needed before the first hour whose features are complete.
WARMUP_HOURS = 48


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    f = pd.DataFrame(index=index)
    f["hour_local"] = local.hour
    f["day_of_week"] = local.dayofweek          # Monday = 0
    f["day_of_month"] = local.day
    f["month"] = local.month
    f["is_weekend"] = (local.dayofweek >= 5).astype(int)
    f["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    f["month_sin"] = np.sin(2 * np.pi * (local.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (local.month - 1) / 12)
    f["doy_sin"] = np.sin(2 * np.pi * (local.dayofyear - 1) / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * (local.dayofyear - 1) / 365.25)
    return f


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the hourly table with all engineered features added.

    The index must be a complete hourly UTC range (fusion guarantees this), so shifting by
    n rows means exactly n hours.
    """
    out = df.copy()
    new = {}
    for col in DYNAMIC:
        if col not in out:
            continue
        s = pd.to_numeric(out[col], errors="coerce").astype(float)
        for lag in LAGS:
            new[f"{col}_lag{lag}h"] = s.shift(lag)
        for n in CHANGES:
            new[f"{col}_chg{n}h"] = s - s.shift(n)
        for w in WINDOWS:
            roll = s.rolling(w, min_periods=w)
            new[f"{col}_mean{w}h"] = roll.mean()
            new[f"{col}_std{w}h"] = roll.std()

    if "precip_mm" in out:
        p = out["precip_mm"].astype(float)
        for w in WINDOWS:
            new[f"precip_sum{w}h"] = p.rolling(w, min_periods=w).sum()

    if {"wind_speed_ms", "wind_dir_deg"} <= set(out.columns):
        rad = np.deg2rad(out["wind_dir_deg"].astype(float))
        speed = out["wind_speed_ms"].astype(float)
        # Meteorological convention: direction is where the wind comes FROM.
        new["wind_u_ms"] = -speed * np.sin(rad)
        new["wind_v_ms"] = -speed * np.cos(rad)

    return pd.concat([out, time_features(out.index), pd.DataFrame(new, index=out.index)], axis=1)


def add_asof_snapshot(df: pd.DataFrame, raw: pd.DataFrame | None, prefix: str, columns: list[str]) -> pd.DataFrame:
    """Latest reading of a late, live-only source that was KNOWN at each hour.

    AQICN arrives 5-14 hours late. Its value at its observation hour is kept by fusion, but a
    live forecast at hour t only knows readings fetched by hour t. So we add
    <col>_latest (value of the newest reading fetched by t) and <prefix>_latest_age_h.
    """
    out = df.copy()
    names = [f"{c}_latest" for c in columns] + [f"{prefix}_latest_age_h"]
    for n in names:
        out[n] = np.nan
    if raw is None or raw.empty:
        return out
    r = raw.reindex(columns=list(dict.fromkeys(["observed_at", "fetched_at"] + columns)))  # a source may omit a value
    ns = "datetime64[ns, UTC]"  # both sides of merge_asof need the same time precision
    r["known_at"] = pd.to_datetime(r["fetched_at"], utc=True).dt.floor("h").astype(ns)
    r["observed_at"] = pd.to_datetime(r["observed_at"], utc=True)
    r = r.sort_values(["known_at", "observed_at"]).drop_duplicates("known_at", keep="last")
    hours = pd.DataFrame({"time": out.index.astype(ns)})
    m = pd.merge_asof(hours, r[["known_at", "observed_at"] + columns], left_on="time",
                      right_on="known_at", direction="backward")
    m.index = out.index
    for c in columns:
        out[f"{c}_latest"] = pd.to_numeric(m[c], errors="coerce")
    out[f"{prefix}_latest_age_h"] = (m["time"] - m["observed_at"]).dt.total_seconds() / 3600
    return out
