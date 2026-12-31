"""Hourly feature pipeline: fetch -> store raw -> fuse -> impute -> features -> targets -> store.

GitHub Actions runs it every hour with no arguments: it (re)processes the last 24 completed
hours, and writes the targets of the 24 issue hours whose t + 24 h is now known.
Re-running is safe: rows are upserted by key, so an hour is updated, never duplicated.
The same script does the historical backfill (Phase 3) with --start and --end.

    python -m pipelines.feature_pipeline                       # last 24 hours (the hourly job)
    python -m pipelines.feature_pipeline --dry-run             # compute and check, write nothing
    python -m pipelines.feature_pipeline --start 2026-12-01 --end 2026-12-02

Exit code 0 = success, 1 = failure (GitHub Actions then marks the run red).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from src.features.dataset import SOURCE_ORDER, fetch_raw, prepare  # noqa: F401 (fetch_raw: tests patch it)
from src.features.engineering import WARMUP_HOURS, add_asof_snapshot, add_features
from src.features.imputation import TARGETS, imputation_report
from src.features.store import (HopsworksStore, Store, city_name, from_raw_long, merge_raw,
                                new_raw_rows, to_feature_rows, to_raw_long)
from src.features.targets import COLUMNS as TARGET_ROW_COLUMNS
from src.ingestion.http import DailyLimitError
from src.features.targets import HORIZON_HOURS, check_targets, make_targets
from src.ingestion import open_meteo

DEFAULT_HOURS = 24
ASOF_COLUMNS = ["aqicn_aqi", "aqicn_pm25_sub", "aqicn_pm10_sub"]


def utc_hour(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).floor("h")


def transform(raw: list[pd.DataFrame], warm: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Raw tables -> the full hourly feature table from warm to end (trim it afterwards)."""
    df = prepare(raw, warm, end)
    sources = df.attrs.get("sources", [])  # pandas drops .attrs when tables are joined
    aq = [f for f in raw if not f.empty and f["source"].iloc[0] == "aqicn"]
    df = add_asof_snapshot(df, aq[0] if aq else None, "aqicn", ASOF_COLUMNS)
    df = add_features(df)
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
    df = transform(raw, idx[0], idx[-1]).iloc[[-1]]
    return [c for c in df.columns if df[c].dtype != object or c.endswith("_fill")]


@dataclass
class Result:
    raw: pd.DataFrame        # raw values to write (new or updated)
    features: pd.DataFrame   # one row per hour in [start, end]
    targets: pd.DataFrame    # one row per issue hour whose t + 24 h is in [start, end]
    table: pd.DataFrame      # the full hourly table (warm-up included), for checks


def window(start=None, end=None, hours: int = DEFAULT_HOURS) -> tuple[pd.Timestamp, pd.Timestamp]:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    end = min(utc_hour(end) if end is not None else now, now)   # latest completed hour
    start = utc_hour(start) if start is not None else end - pd.Timedelta(hours=hours - 1)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    return start, end


def _slice(frames: list[pd.DataFrame], a: pd.Timestamp, b: pd.Timestamp) -> list[pd.DataFrame]:
    """Rows of already-downloaded raw tables observed between a and b (inclusive)."""
    out = []
    for f in frames:
        obs = pd.to_datetime(f["observed_at"], utc=True).dt.floor("h")
        part = f[(obs >= a) & (obs <= b)]
        if not part.empty:
            out.append(part)
    return out


def compute(store: Store, start: pd.Timestamp, end: pd.Timestamp, keyed: bool = True,
            read_stored: bool = True, prefetched: list[pd.DataFrame] | None = None) -> Result:
    """Everything except writing: fetch, merge with stored raw, features, targets, checks.

    `prefetched`: raw tables already downloaded for a larger window (the backfill fetches a
    whole batch once); only the rows inside this window are used.
    """
    warm = start - pd.Timedelta(hours=WARMUP_HOURS)
    city = city_name()

    t0 = time.time()
    frames = _slice(prefetched, warm, end) if prefetched is not None else fetch_raw(warm, end, keyed=keyed)
    fresh = to_raw_long(frames, city)
    if prefetched is None:
        print(f"  fetched {len(fresh):,} raw values from {fresh['source'].nunique()} sources "
              f"in {time.time() - t0:.1f} s")
    stored = store.read_raw(warm, end) if read_stored else pd.DataFrame()
    if read_stored:
        print(f"  read {len(stored):,} stored raw values for the window")
    raw_all = merge_raw(stored, fresh)

    table = transform(from_raw_long(raw_all, SOURCE_ORDER), warm, end)
    features = to_feature_rows(table.loc[start:end], city, feature_columns())
    # Issue hours whose label hour (t + 24 h) falls inside [start, end] get their targets now.
    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    targets = make_targets(table, max(start - horizon, warm), end - horizon)
    check_targets(table, targets)
    target_rows = to_feature_rows(targets, city, TARGET_ROW_COLUMNS)

    expected = int((end - start) / pd.Timedelta(hours=1)) + 1
    if len(features) != expected or features["ts"].duplicated().any():
        raise RuntimeError(f"expected {expected} unique hours, got {len(features)}")
    missing = {c: int(features[c].isna().sum()) for c in TARGETS if features[c].isna().any()}
    if missing:
        raise RuntimeError(f"targets still missing after imputation: {missing}")
    return Result(new_raw_rows(fresh, stored), features, target_rows, table)


def write(store: Store, r: Result) -> None:
    t0 = time.time()
    store.write_raw(r.raw)
    store.write_features(r.features)
    store.write_targets(r.targets)
    print(f"  wrote {len(r.raw):,} raw values, {len(r.features)} feature rows and "
          f"{len(r.targets)} target rows in {time.time() - t0:.1f} s")


def run(store: Store, start=None, end=None, keyed: bool = True, dry_run: bool = False) -> pd.DataFrame:
    start, end = window(start, end)
    print(f"Processing {start} -> {end} UTC ({int((end - start) / pd.Timedelta(hours=1)) + 1} hours, "
          f"warm-up {WARMUP_HOURS} h)")
    r = compute(store, start, end, keyed=keyed, read_stored=not dry_run)
    print(f"Sources: {', '.join(r.table.attrs.get('sources', []))}")
    print(f"Feature rows: {len(r.features)} x {r.features.shape[1]} columns; "
          f"target rows: {len(r.targets)}")
    print(imputation_report(r.table.loc[start:end]).to_string())
    if dry_run:
        print("Dry run: nothing written.")
        return r.features
    write(store, r)
    return r.features


def _github_output(name: str, value: str) -> None:
    """Tell later GitHub Actions jobs about this run (no-op outside GitHub Actions)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather hourly feature pipeline")
    p.add_argument("--start", help="first hour to process (UTC), e.g. 2026-12-01")
    p.add_argument("--end", help="last hour to process (UTC); default: the latest completed hour")
    p.add_argument("--dry-run", action="store_true", help="compute and check, but write nothing")
    p.add_argument("--no-keys", action="store_true", help="Open-Meteo only (no OpenWeather/AQICN)")
    p.add_argument("--wait", action="store_true", help="wait until Hopsworks has finished writing")
    a = p.parse_args(argv)
    try:
        store = HopsworksStore(wait=a.wait)
        run(store, a.start, a.end, keyed=not a.no_keys, dry_run=a.dry_run)
        if not a.dry_run and a.start is None and a.end is None:
            sync_after_outage(store, keyed=not a.no_keys)
    except DailyLimitError as e:
        # Not our usage: the quota is per IP and GitHub runners share IPs. Nothing is lost,
        # because the next run re-fetches the last 24 hours. Skip quietly instead of failing.
        print(f"[skip] {e}. Nothing written; the next run redoes the last 24 hours.")
        _github_output("skipped", "true")
        return 0
    except Exception as e:  # noqa: BLE001
        if a.dry_run:
            print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(f"[fallback] the Feature Store failed ({type(e).__name__}: {str(e)[:200]}); computing the "
              "features without it and saving them to the snapshot instead")
        try:
            fallback_run(a)
        except Exception as e2:  # noqa: BLE001 - any failure must turn the GitHub Actions run red
            print(f"FAILED: {type(e2).__name__}: {e2}", file=sys.stderr)
            return 1
        print("::warning::Hopsworks unreachable: features saved to the fallback snapshot only")
        _github_output("fallback", "true")
    return 0


def sync_after_outage(store: Store, keyed: bool = True, now: int | None = None) -> None:
    """Hopsworks works again after running on the backup: recompute and write every hour since
    the outage started (raw values, features, targets), then record that Hopsworks is the active
    source again. If the catch-up fails, the outage stays recorded and the next run tries again."""
    from src.utils import snapshot as SN

    old = SN.read_status()
    now = int(time.time()) if now is None else now
    since = old.get("outage_since")
    if since:
        start = utc_hour(pd.Timestamp(since, unit="s", tz="UTC"))
        print(f"[sync] Hopsworks is back; writing the hours missed since {start} UTC")
        try:
            run(store, start=start, keyed=keyed)
        except Exception as e:  # noqa: BLE001
            print(f"[sync] catch-up failed ({type(e).__name__}: {str(e)[:200]}); will retry next run")
            return
    if old.get("active_source") != "hopsworks" or since:
        SN.publish({SN.STATUS: SN.json_bytes(SN.status_after(old, "hopsworks", now))})


def fallback_run(a) -> None:
    """Hopsworks down: the same features from the freshly fetched data (24 h + 48 h warm-up is
    enough for every lag and rolling window), merged into the snapshot's recent features."""
    from src.eda.load import tidy
    from src.features.store import MemoryStore
    from src.utils import snapshot as SN

    fresh = tidy(run(MemoryStore(), a.start, a.end, keyed=not a.no_keys))
    try:
        old = SN.fetch_parquet("recent_features.parquet")
        old.index = pd.to_datetime(old.index, utc=True)
    except Exception:  # noqa: BLE001 - no snapshot yet
        old = pd.DataFrame()
    merged = SN.merge_features(old, fresh)
    status = SN.status_after(SN.read_status(), "backup", int(time.time()))
    if not SN.publish({"recent_features.parquet": SN.parquet_bytes(merged), SN.STATUS: SN.json_bytes(status)}):
        raise RuntimeError("Hopsworks is down and the snapshot could not be updated either")


if __name__ == "__main__":
    sys.exit(main())
