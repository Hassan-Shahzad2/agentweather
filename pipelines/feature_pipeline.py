"""Hourly feature pipeline: fetch -> store raw -> fuse -> impute -> features -> store features.

GitHub Actions runs it every hour with no arguments: it (re)processes the last 24 completed
hours. Re-running is safe: rows are upserted by key, so an hour is updated, never duplicated.
The same script does the historical backfill (Phase 3) with --start and --end.

    python -m pipelines.feature_pipeline                       # last 24 hours (the hourly job)
    python -m pipelines.feature_pipeline --dry-run             # compute and check, write nothing
    python -m pipelines.feature_pipeline --start 2026-12-01 --end 2026-12-02

Exit code 0 = success, 1 = failure (GitHub Actions then marks the run red).
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from src.features.dataset import SOURCE_ORDER, fetch_raw, prepare
from src.features.engineering import WARMUP_HOURS, add_asof_snapshot, add_features
from src.features.imputation import TARGETS, imputation_report
from src.features.store import (HopsworksStore, Store, city_name, from_raw_long, merge_raw,
                                new_raw_rows, to_feature_rows, to_raw_long)
from src.ingestion import aqicn, open_meteo, openweather

DEFAULT_HOURS = 24
ASOF_COLUMNS = ["aqicn_aqi", "aqicn_pm25_sub", "aqicn_pm10_sub"]


def utc_hour(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).floor("h")


def transform(raw: list[pd.DataFrame], warm: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Raw tables -> the final hourly feature table for [start, end]."""
    df = prepare(raw, warm, end)
    sources = df.attrs.get("sources", [])  # pandas drops .attrs when tables are joined
    aq = [f for f in raw if not f.empty and f["source"].iloc[0] == "aqicn"]
    df = add_asof_snapshot(df, aq[0] if aq else None, "aqicn", ASOF_COLUMNS)
    df = add_features(df)
    df = df.loc[start:end].copy()
    df.attrs["sources"] = sources
    return df


@lru_cache(maxsize=1)
def feature_columns() -> list[str]:
    """The fixed column list of weather_features: what transform() makes when EVERY source
    is present. Computed from a synthetic all-sources sample, so it always matches the code."""
    idx = pd.date_range("2026-01-01", periods=WARMUP_HOURS + 2, freq="h", tz="UTC")
    stamp = pd.Timestamp("2026-01-03", tz="UTC")

    def sample(source, names):
        return pd.DataFrame({"source": source, "observed_at": idx, "fetched_at": stamp,
                             **{n: 1.0 for n in names}})

    owm_weather = ["owm_temp_c", "owm_humidity_pct", "owm_pressure_hpa", "owm_rain_mm",
                   "owm_wind_speed_ms", "owm_wind_dir_deg", "owm_cloud_pct"]
    owm_air = ["owm_aqi_1_5", "owm_pm2_5", "owm_pm10", "owm_no2", "owm_o3", "owm_so2", "owm_co", "owm_nh3"]
    aqicn_cols = ["aqicn_station_idx", "aqicn_aqi", "aqicn_pm25_sub", "aqicn_pm10_sub",
                  "aqicn_temp_c", "aqicn_humidity_pct", "aqicn_age_h"]
    raw = [sample("open_meteo_weather_hist", open_meteo.WEATHER_VARS.values()),
           sample("open_meteo_air", open_meteo.AIR_VARS.values()),
           sample("owm_air", owm_air), sample("owm_weather", owm_weather), sample("aqicn", aqicn_cols)]
    df = transform(raw, idx[0], idx[-1], idx[-1])
    return [c for c in df.columns if df[c].dtype != object or c.endswith("_fill")]


def run(store: Store, start=None, end=None, keyed: bool = True, dry_run: bool = False) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    end = min(utc_hour(end) if end is not None else now, now)   # latest completed hour
    start = utc_hour(start) if start is not None else end - pd.Timedelta(hours=DEFAULT_HOURS - 1)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    warm = start - pd.Timedelta(hours=WARMUP_HOURS)
    city = city_name()
    print(f"Processing {start} -> {end} UTC ({int((end - start) / pd.Timedelta(hours=1)) + 1} hours, "
          f"warm-up from {warm})")

    t0 = time.time()
    fresh = to_raw_long(fetch_raw(warm, end, keyed=keyed), city)
    print(f"Fetched {len(fresh):,} raw values from {fresh['source'].nunique()} sources "
          f"in {time.time() - t0:.1f} s")

    stored = store.read_raw(warm, end) if not dry_run else pd.DataFrame()
    print(f"Read {len(stored):,} stored raw values for the window")
    to_write = new_raw_rows(fresh, stored)
    raw_all = merge_raw(stored, fresh)

    df = transform(from_raw_long(raw_all, SOURCE_ORDER), warm, start, end)
    rows = to_feature_rows(df, city, feature_columns())

    expected = int((end - start) / pd.Timedelta(hours=1)) + 1
    if len(rows) != expected or rows["ts"].duplicated().any():
        raise RuntimeError(f"expected {expected} unique hours, got {len(rows)}")
    missing = {c: int(rows[c].isna().sum()) for c in TARGETS if rows[c].isna().any()}
    if missing:
        raise RuntimeError(f"targets still missing after imputation: {missing}")

    print(f"Sources: {', '.join(df.attrs.get('sources', []))}")
    print(f"Feature rows: {len(rows)} x {rows.shape[1]} columns")
    print(imputation_report(df).to_string())
    if dry_run:
        print("Dry run: nothing written.")
        return rows

    t0 = time.time()
    store.write_raw(to_write)
    store.write_features(rows)
    print(f"Wrote {len(to_write):,} raw values and {len(rows)} feature rows in {time.time() - t0:.1f} s")
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather hourly feature pipeline")
    p.add_argument("--start", help="first hour to process (UTC), e.g. 2026-12-01")
    p.add_argument("--end", help="last hour to process (UTC); default: the latest completed hour")
    p.add_argument("--dry-run", action="store_true", help="compute and check, but write nothing")
    p.add_argument("--no-keys", action="store_true", help="Open-Meteo only (no OpenWeather/AQICN)")
    p.add_argument("--wait", action="store_true", help="wait until Hopsworks has finished writing")
    a = p.parse_args(argv)
    try:
        run(HopsworksStore(wait=a.wait), a.start, a.end, keyed=not a.no_keys, dry_run=a.dry_run)
    except Exception as e:  # noqa: BLE001 - any failure must turn the GitHub Actions run red
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
