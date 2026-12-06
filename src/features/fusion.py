"""Fusion and time alignment: many raw source tables -> exactly one row per UTC hour.

Rules (documented in docs/data_sources.md):
1. Every raw row is placed at its OBSERVATION hour: observed_at converted to UTC and floored
   to the hour. Fetch time is never used for alignment.
2. Two readings from the same source in one hour: keep the latest observation.
3. Sources are never averaged. Open-Meteo columns are the targets; OpenWeather (owm_) and
   AQICN (aqicn_) columns sit next to them as separate features.
4. When two tables give the same column (Open-Meteo live and history), the table listed
   first wins and the next one only fills its empty hours.
5. Hours that no source covered stay as empty rows (they are filled in imputation.py).
"""

from __future__ import annotations

import pandas as pd

from src.features.aqi import us_aqi_from_hourly_pm

META_COLUMNS = {"source", "observed_at", "fetched_at", "time"}


def hourly_index(start, end) -> pd.DatetimeIndex:
    start = pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end).tz_convert("UTC") if pd.Timestamp(end).tzinfo else pd.Timestamp(end, tz="UTC")
    return pd.date_range(start.floor("h"), end.floor("h"), freq="h", name="time")


def align(frame: pd.DataFrame) -> pd.DataFrame:
    """One raw table -> one row per observation hour, indexed by `time`."""
    f = frame.copy()
    f["observed_at"] = pd.to_datetime(f["observed_at"], utc=True)
    f["time"] = f["observed_at"].dt.floor("h")
    sort_cols = ["time", "observed_at"] + (["fetched_at"] if "fetched_at" in f else [])
    f = f.sort_values(sort_cols).drop_duplicates("time", keep="last")
    return f.drop(columns=[c for c in META_COLUMNS if c in f and c != "time"]).set_index("time")


def fuse(frames: list[pd.DataFrame], start, end) -> pd.DataFrame:
    """Combine raw tables (in priority order) into one hourly table from start to end."""
    out = pd.DataFrame(index=hourly_index(start, end))
    for frame in frames:
        if frame is None or frame.empty:
            continue
        aligned = align(frame).reindex(out.index)
        for col in aligned.columns:
            out[col] = out[col].combine_first(aligned[col]) if col in out else aligned[col]
    return add_owm_us_aqi(out)


def add_owm_us_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """OpenWeather PM2.5/PM10 (µg/m³) -> US AQI, so it is comparable with Open-Meteo's aqi_us."""
    if "owm_pm2_5" in df and "owm_pm10" in df:
        df["owm_us_aqi"] = us_aqi_from_hourly_pm(df["owm_pm2_5"].astype(float), df["owm_pm10"].astype(float))
    return df
