"""Copy every Feature Store table from its old HUDI version to the new DELTA version.

Why: every write to a HUDI feature group starts a Spark job on Hopsworks, and those jobs use the
free tier's monthly compute budget (about 9 jobs per hourly run). DELTA feature groups are
written straight from Python (delta-rs), with no job. See docs/ISSUES.md.

Reads use the Hopsworks Query Service (no job). Writes are appends to the new DELTA tables.
Safe to run again: each table only copies rows newer than what the new version already holds
("top-up"), so running it after the merge picks up the hours the old pipeline wrote meanwhile.

    python -m pipelines.migrate_delta            # copy / top up everything
    python -m pipelines.migrate_delta --check    # only compare row counts
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src.agents import ledger as L
from src.features import store as S
from src.features.targets import COLUMNS as TARGET_ROW_COLUMNS
from src.features.targets import FLAG_COLUMNS, TARGET_COLUMNS, make_targets
from src.training import registry as R

CHUNK = 400_000  # rows per append: keeps memory and request sizes small


def tables():
    """(name, old version, key, time column for top-up, dedupe column, how to open the new group)."""
    out = []
    for name in (S.RAW_FG, S.FEATURES_FG, S.TARGETS_FG):
        key, order = S.NEWEST_BY[name]
        out.append((name, S.OLD_VERSIONS[name], key, "ts", order, "store"))
    for name, (key, _) in L.GROUPS.items():
        out.append((name, L.OLD_VERSION, key, L.TIME_COLUMN[name], "written_ts", "ledger"))
    out.append((R.PROMOTIONS_FG, 1, ["metric", "decided_ts"], "decided_ts", "decided_ts", "promotions"))
    return out


def _get(fs, name, version):
    try:
        return fs.get_feature_group(name, version=version)
    except Exception:  # noqa: BLE001 - does not exist
        return None


def _max(fg, col):
    if fg is None:
        return None
    try:
        df = fg.select([col]).read()
    except Exception:  # noqa: BLE001 - exists but empty
        return None
    return None if df.empty else int(pd.to_numeric(df[col]).max())


def _new_group(store, ledger, fs, kind, name, key):
    if kind == "store":
        desc = {S.RAW_FG: "Raw values from every source, one row per value (city, source, variable, "
                          "observed hour). Snapshots are written once.",
                S.FEATURES_FG: "Hourly fused, imputed and engineered features for Lahore (UTC), "
                               "one row per hour.",
                S.TARGETS_FG: "24-hours-ahead targets for each issue hour t: target_<metric> = metric "
                              "at t + 24 h, with imputation flags."}[name]
        return store._group(name, key, desc, create=True)
    if kind == "ledger":
        return ledger._group(name, create=True)
    return fs.get_or_create_feature_group(
        name=R.PROMOTIONS_FG, version=R.PROMOTIONS_VERSION, primary_key=key,
        description="Every Model Registry promotion decision: candidate vs production on the "
                    "same validation window (kept or replaced).",
        online_enabled=False, time_travel_format="DELTA", stream=False, statistics_config=False)


def _new_version(kind, name):
    if kind == "store":
        return S.GROUP_VERSIONS[name]
    return L.VERSION if kind == "ledger" else R.PROMOTIONS_VERSION


def repair_targets(store, days: int = 60) -> int:
    """Rebuild the targets of the last `days` days from the stored features, and write the rows
    that differ. Fixes targets left stale by a failed HUDI write (target(t) != value(t + 24 h))."""
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)
    f = store.read_features(start, end)
    t = store.read_targets(start, end)
    if f.empty or t.empty:
        return 0
    table = f.set_index(pd.to_datetime(f["time"], utc=True)).sort_index()
    table = table[~table.index.duplicated(keep="last")]
    table = table.reindex(pd.date_range(table.index.min(), table.index.max(), freq="h"))
    if table["ts"].isna().any():
        print(f"repair: {int(table['ts'].isna().sum())} hours missing in the features, skipped")
        return 0
    fresh = make_targets(table)
    stored = t.set_index(pd.to_datetime(t["time"], utc=True))
    common = fresh.index.intersection(stored.index)
    diff = np.zeros(len(common), dtype=bool)
    for c in TARGET_COLUMNS + FLAG_COLUMNS:
        a = fresh.loc[common, c].astype(float).to_numpy()
        b = stored.loc[common, c].astype(float).to_numpy()
        diff |= ~np.isclose(a, b, equal_nan=True)
    wrong = common[diff]
    if len(wrong):
        rows = S.to_feature_rows(fresh.loc[wrong], S.city_name(), TARGET_ROW_COLUMNS)
        store.write_targets(rows)
    print(f"repair: {len(common):,} targets compared, {len(wrong)} rebuilt "
          f"({', '.join(str(x) for x in wrong[:5])})")
    return len(wrong)


def migrate(check_only: bool = False) -> bool:
    store = S.HopsworksStore()
    fs = store.fs
    ledger = L.HopsworksLedger(fs=fs)
    ok = True
    for name, old_v, key, tcol, order, kind in tables():
        t0 = time.time()
        old = _get(fs, name, old_v)
        if old is None:
            print(f"{name}: no old v{old_v}, nothing to copy")
            continue
        new_v = _new_version(kind, name)
        new = _get(fs, name, new_v)
        since = _max(new, tcol)
        q = old.select_all()
        if since is not None:
            q = q.filter(getattr(old, tcol) > since)
        df = q.read()
        df = S.newest_rows(df, key, order)
        for c in ("time", "observed_at", "fetched_at"):
            if c in df:
                df[c] = pd.to_datetime(df[c], utc=True)
        label = f"{name} v{old_v} -> v{new_v}"
        if check_only:
            print(f"{label}: {len(df):,} rows not yet copied"
                  + (f" (new holds up to {tcol}={since})" if since is not None else " (new is empty)"))
            ok &= df.empty
            continue
        if df.empty:
            print(f"{label}: up to date")
            continue
        fg = _new_group(store, ledger, fs, kind, name, key)
        df = df.sort_values(tcol, kind="stable").reset_index(drop=True)
        for i in range(0, len(df), CHUNK):
            fg.insert(df.iloc[i:i + CHUNK], operation="insert")
        print(f"{label}: copied {len(df):,} rows in {time.time() - t0:.0f} s")
    if not check_only:
        repair_targets(store)
        store.ensure_training_view(TARGET_COLUMNS, FLAG_COLUMNS + ["target_time"])
        print(f"Training Feature View ready: {S.TRAINING_VIEW} v{S.TRAINING_VIEW_VERSION}")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="only report rows not yet copied")
    a = p.parse_args()
    ok = migrate(check_only=a.check)
    if a.check:
        print("All copied." if ok else "Some rows are not copied yet.")
    return 0 if ok or not a.check else 1


if __name__ == "__main__":
    sys.exit(main())
