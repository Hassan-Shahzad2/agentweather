"""One call -> a fused, gap-free hourly table for any time range.

    from src.features.dataset import build_hourly
    df = build_hourly("2026-12-01", "2026-12-06 08:00")

Steps: fetch raw tables -> fuse (one row per UTC hour) -> causal imputation -> rain flag.
Run it from the terminal to see a summary:

    python -m src.features.dataset --days 3
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.features.fusion import fuse
from src.features.imputation import TARGETS, impute, imputation_report
from src.ingestion import aqicn, open_meteo, openweather

WARMUP_HOURS = 48     # fetched before `start` so gaps at the start can be filled from the past
LIVE_WINDOW_DAYS = 3  # ranges ending this close to now also use the live Forecast API
RAIN_THRESHOLD_MM = 0.1


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).floor("h")


def _try(name: str, fn, *args) -> pd.DataFrame | None:
    """Keyed sources are optional: a missing key or a failed call is reported, not fatal."""
    try:
        return fn(*args)
    except RuntimeError as e:
        print(f"[skip] {name}: {e}")
        return None


def fetch_raw(start, end, keyed: bool = True) -> list[pd.DataFrame]:
    """All raw tables for [start, end] in priority order (first table wins on shared columns)."""
    start, end = _utc(start), _utc(end)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    frames = []
    if end >= now - pd.Timedelta(days=LIVE_WINDOW_DAYS):
        frames.append(open_meteo.fetch_weather_recent(past_days=LIVE_WINDOW_DAYS))
    frames.append(open_meteo.fetch_weather_history(start.date(), end.date()))
    frames.append(open_meteo.fetch_air_quality(start.date(), end.date()))
    if keyed:
        frames.append(_try("OpenWeather air pollution", openweather.fetch_air_pollution_history,
                           start - pd.Timedelta(hours=24), end))  # 24 h extra for the AQI average
        if end >= now - pd.Timedelta(hours=1):  # "now" sources only make sense for a live range
            frames.append(_try("OpenWeather current weather", openweather.fetch_current_weather))
            frames.append(_try("AQICN station", aqicn.fetch_station))
    return [f for f in frames if f is not None]


# Order matters: when two sources give the same column, the first one wins (see fusion.py).
SOURCE_ORDER = ["open_meteo_weather_live", "open_meteo_weather_hist", "open_meteo_air",
                "owm_air", "owm_weather", "aqicn"]


def prepare(raw: list[pd.DataFrame], start, end) -> pd.DataFrame:
    """Raw tables -> fused, imputed hourly table from start to end, with the rain flag."""
    rank = {s: i for i, s in enumerate(SOURCE_ORDER)}
    raw = sorted([f for f in raw if f is not None and not f.empty],
                 key=lambda f: rank.get(f["source"].iloc[0], len(rank)))
    df = impute(fuse(raw, start, end))
    df["rain_occurred"] = (df["precip_mm"] >= RAIN_THRESHOLD_MM).astype(int)
    df.attrs["sources"] = sorted({f["source"].iloc[0] for f in raw})
    return df


def build_hourly(start, end=None, keyed: bool = True) -> pd.DataFrame:
    """Fused, imputed table with exactly one row per UTC hour from start to end (inclusive)."""
    start = _utc(start)
    end = _utc(end) if end is not None else pd.Timestamp.now(tz="UTC").floor("h")
    end = min(end, pd.Timestamp.now(tz="UTC").floor("h"))  # never past the current hour
    warm = start - pd.Timedelta(hours=WARMUP_HOURS)

    df = prepare(fetch_raw(warm, end, keyed=keyed), warm, end)
    sources = df.attrs["sources"]
    df = df.loc[start:end].copy()
    df.attrs["sources"] = sources
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Build the fused hourly table and print a summary.")
    p.add_argument("--days", type=int, default=3, help="how many days back from now")
    p.add_argument("--start", help="start (UTC), e.g. 2026-12-01; overrides --days")
    p.add_argument("--end", help="end (UTC); default: the current hour")
    p.add_argument("--no-keys", action="store_true", help="Open-Meteo only (no API keys needed)")
    a = p.parse_args()

    end = _utc(a.end) if a.end else pd.Timestamp.now(tz="UTC").floor("h")
    start = _utc(a.start) if a.start else end - pd.Timedelta(days=a.days)
    df = build_hourly(start, end, keyed=not a.no_keys)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"Rows: {len(df)} hours from {df.index.min()} to {df.index.max()} (UTC)")
    print(f"Expected: {int((df.index.max() - df.index.min()) / pd.Timedelta(hours=1)) + 1}, "
          f"duplicate hours: {int(df.index.duplicated().sum())}")
    print(f"Sources used: {', '.join(df.attrs['sources'])}")
    print(f"Impossible values removed: {df.attrs.get('invalid_counts')}")
    print("\nHow each target hour was filled:")
    print(imputation_report(df).to_string())
    extra = [c for c in ("owm_temp_c", "owm_us_aqi", "aqicn_aqi") if c in df]
    print("\nLast 3 hours:")
    print(df[TARGETS + ["rain_occurred"] + extra].tail(3).round(2).to_string())


if __name__ == "__main__":
    main()
