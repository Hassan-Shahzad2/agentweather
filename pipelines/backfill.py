"""Historical backfill: the SAME feature pipeline, run over past dates in monthly pieces.

    python -m pipelines.backfill                        # 2022-08-05 -> now (about 37,000 hours)
    python -m pipelines.backfill --start 2026-11-01     # a shorter window
    python -m pipelines.backfill --dry-run              # compute and check, write nothing
    python -m pipelines.backfill --check                # validate what is in the Feature Store

How it works
- The window is cut into months. Each month is computed with pipelines/feature_pipeline.py's
  compute(): same fetch, fusion, imputation, features and targets as the hourly job, so training
  data and live data are built by one code path (brief BF-1).
- Months are written in batches (default 6 months), one batch at a time, waiting for Hopsworks
  to finish each write: two HUDI writes to the same table at once can conflict.
- Resumable: a batch whose hours are all in weather_features already is skipped, so after a
  failure you just run the same command again.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import pipelines.feature_pipeline as fp
from pipelines.feature_pipeline import Result, compute, utc_hour, window, write
from src.features.engineering import WARMUP_HOURS
from src.features.imputation import TARGETS
from src.features.store import HopsworksStore, Store
from src.features.targets import FLAG_COLUMNS, HORIZON_HOURS, TARGET_COLUMNS

BACKFILL_START = "2022-08-05"   # first full day of Open-Meteo US AQI (docs/data_sources.md)
RECENT_DAYS = 7                 # pieces this close to now also merge stored live snapshots


def months(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Cut [start, end] into calendar-month pieces (hour precision, inclusive)."""
    pieces, a = [], start
    while a <= end:
        next_month = (a.tz_convert(None).to_period("M") + 1).to_timestamp().tz_localize("UTC")
        b = min(next_month - pd.Timedelta(hours=1), end)
        pieces.append((a, b))
        a = b + pd.Timedelta(hours=1)
    return pieces


def hours_in(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return int((b - a) / pd.Timedelta(hours=1)) + 1


def combine(results: list[Result]) -> Result:
    cat = lambda name: pd.concat([getattr(r, name) for r in results], ignore_index=True)  # noqa: E731
    return Result(cat("raw"), cat("features"), cat("targets"), pd.DataFrame())


def run_backfill(store: Store, start=BACKFILL_START, end=None, keyed: bool = True,
                 batch_months: int = 6, dry_run: bool = False) -> dict:
    start, end = window(utc_hour(start), end)
    pieces = months(start, end)
    batches = [pieces[i:i + batch_months] for i in range(0, len(pieces), batch_months)]
    now = pd.Timestamp.now(tz="UTC")
    print(f"Backfill {start} -> {end} UTC: {hours_in(start, end):,} hours, {len(pieces)} months, "
          f"{len(batches)} batches")
    stats = {"written_hours": 0, "skipped_hours": 0, "batches": len(batches)}

    for n, batch in enumerate(batches, 1):
        a, b = batch[0][0], batch[-1][1]
        label = f"[{n}/{len(batches)}] {a:%Y-%m-%d} -> {b:%Y-%m-%d}"
        if not dry_run:
            # Complete only if BOTH the features and the targets are there: a write can fail
            # between the two tables (the features of a batch saved, its targets not).
            last_issue = b - pd.Timedelta(hours=HORIZON_HOURS)
            have = store.stored_hours(a, b)
            have_t = store.stored_target_hours(a, last_issue) if last_issue >= a else set()
            if len(have) >= hours_in(a, b) and len(have_t) >= max(hours_in(a, last_issue), 0):
                print(f"{label}: already stored, skipped")
                stats["skipped_hours"] += hours_in(a, b)
                continue
        t0 = time.time()
        # One download for the whole batch (plus warm-up), then each month is computed from it:
        # far fewer API requests than fetching month by month.
        raw = fp.fetch_raw(a - pd.Timedelta(hours=WARMUP_HOURS), b, keyed=keyed)
        print(f"{label}: downloaded {sum(len(f) for f in raw):,} raw rows in {time.time() - t0:.0f} s, "
              f"computing {len(batch)} months")
        results = []
        for pa, pb in batch:
            recent = pb >= now - pd.Timedelta(days=RECENT_DAYS)
            results.append(compute(store, pa, pb, keyed=keyed, read_stored=recent and not dry_run,
                                   prefetched=raw))
        r = combine(results)
        if r.features["ts"].duplicated().any() or len(r.features) != hours_in(a, b):
            raise RuntimeError(f"{label}: expected {hours_in(a, b)} unique hours, got {len(r.features)}")
        print(f"{label}: {len(r.features):,} feature rows, {len(r.targets):,} target rows, "
              f"{len(r.raw):,} raw values (computed in {time.time() - t0:.0f} s)")
        if not dry_run:
            write(store, r)
        stats["written_hours"] += len(r.features)
    if not dry_run:
        # The Feature View the training pipeline (Phase 5) reads from: features joined to targets.
        store.ensure_training_view(TARGET_COLUMNS, FLAG_COLUMNS + ["target_time"])
        print("Training Feature View ready: weather_training")
    return stats


def check(store: Store, start=BACKFILL_START, end=None) -> bool:
    """Validate the Feature Store: one row per hour, targets match, imputed shares."""
    given_end = end
    start, end = window(utc_hour(start), end)
    f = store.read_features(start, end)
    if given_end is None and not f.empty:
        # No end given: check up to the newest stored hour. The clock may have passed the next
        # hour since the last write, and that hour is not "missing", just not computed yet.
        end = min(end, pd.to_datetime(int(f["ts"].max()), unit="s", utc=True))
    t = store.read_targets(start - pd.Timedelta(hours=HORIZON_HOURS), end)
    expected = hours_in(start, end)
    ok = True
    print(f"Window {start} -> {end} UTC: {expected:,} hours expected")

    dupes = int(f["ts"].duplicated().sum()) if not f.empty else 0
    have = set(f["ts"]) if not f.empty else set()
    want = set(((pd.date_range(start, end, freq="h") - pd.Timestamp("1970-01-01", tz="UTC"))
                // pd.Timedelta(seconds=1)).astype("int64"))
    missing = sorted(want - have)
    print(f"weather_features: {len(f):,} rows, {dupes} duplicate hours, {len(missing)} missing hours")
    if missing:
        first = pd.to_datetime(missing[:5], unit="s", utc=True)
        print(f"  first missing: {', '.join(str(x) for x in first)}")
    ok &= dupes == 0 and not missing

    tdupes = int(t["ts"].duplicated().sum()) if not t.empty else 0
    last_issue = end - pd.Timedelta(hours=HORIZON_HOURS)
    want_t = set(((pd.date_range(start, last_issue, freq="h") - pd.Timestamp("1970-01-01", tz="UTC"))
                  // pd.Timedelta(seconds=1)).astype("int64"))
    missing_t = sorted(want_t - (set(t["ts"]) if not t.empty else set()))
    print(f"weather_targets: {len(t):,} rows, {tdupes} duplicate hours, {len(missing_t)} missing "
          f"issue hours (the newest {HORIZON_HOURS} hours have none: forecast only)")
    if missing_t:
        first = pd.to_datetime(missing_t[:5], unit="s", utc=True)
        print(f"  first missing: {', '.join(str(x) for x in first)}")
    ok &= tdupes == 0 and not missing_t

    if not f.empty and not t.empty:
        fi = f.set_index("ts")
        sample = t.sample(min(200, len(t)), random_state=0)
        bad = 0
        for _, row in sample.iterrows():
            later = row["ts"] + HORIZON_HOURS * 3600
            if later in fi.index:
                for m in ("aqi_us", "temp_c", "humidity_pct"):
                    bad += not np.isclose(row[f"target_{m}"], fi.loc[later, m])
        print(f"Spot check target(t) == value(t + 24 h): {len(sample)} rows, {bad} mismatches")
        ok &= bad == 0

        print("Share of hours imputed per target metric:")
        for m in TARGETS:
            share = f[f"{m}_imputed"].mean() * 100
            print(f"  {m:<14} {share:6.2f} %")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather historical backfill")
    p.add_argument("--start", default=BACKFILL_START, help=f"first hour (UTC), default {BACKFILL_START}")
    p.add_argument("--end", help="last hour (UTC); default: the latest completed hour")
    p.add_argument("--batch-months", type=int, default=6, help="months per Hopsworks write")
    p.add_argument("--dry-run", action="store_true", help="compute and check, write nothing")
    p.add_argument("--no-keys", action="store_true", help="Open-Meteo only")
    p.add_argument("--check", action="store_true", help="only validate what is stored")
    a = p.parse_args(argv)
    try:
        if a.check:
            return 0 if check(HopsworksStore(), a.start, a.end) else 1
        stats = run_backfill(HopsworksStore(wait=True), a.start, a.end, keyed=not a.no_keys,
                             batch_months=a.batch_months, dry_run=a.dry_run)
        verb = "computed (dry run, nothing written)" if a.dry_run else "written"
        print(f"Done: {stats['written_hours']:,} hours {verb}, {stats['skipped_hours']:,} skipped")
    except Exception as e:  # noqa: BLE001 - any failure must give a non-zero exit code
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
