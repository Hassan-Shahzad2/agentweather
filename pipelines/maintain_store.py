"""Delta table upkeep: compact small files, checkpoint the log, remove unreferenced files.

Every hourly write adds a commit to each Delta table's log, and delta-rs (the client that
writes them) never writes a checkpoint, so every open replays the whole log. Each open got
slower with every commit (runs took 5 min on 13 Dec, 35-60 min by 19 Dec). This writes a
checkpoint, compacts the small files, prunes the covered log entries and vacuums files no
longer referenced.

All of it runs in this Python process with delta-rs, so it starts no paid Hopsworks job.

Run:  python -m pipelines.maintain_store            (all tables)
      python -m pipelines.maintain_store --report   (file counts only, changes nothing)
"""
from __future__ import annotations

import argparse
import sys
import time

from src.agents import ledger
from src.features import store
from src.training import registry

VACUUM_RETENTION_HOURS = 168  # Delta's own default: keep a week of old files for readers in flight
# How long commit-log entries are kept once a checkpoint covers them. Delta's default is 30
# days, but every write lists the whole log directory over HDFS, so with ~30 commits a day
# per table each write got slower (2 min on 14 Dec, 13 min by 22 Dec). Two days is plenty:
# a checkpoint is written every day, and nothing here needs older time travel.
LOG_RETENTION = "interval 2 days"
# Commits between automatic checkpoints. Every write first replays all commits since the last
# checkpoint, each one a slow read over HDFS. Delta's default is 100, which these tables never
# reach in a day (about 30 commits), so until the daily upkeep every write replayed the whole
# day: about 90 s per write after the upkeep, 270 s by the next morning, and the agents job
# went over its 30-minute limit (25 Dec). delta-rs writes a checkpoint by itself after every
# CHECKPOINT_INTERVAL-th commit, so the replay never grows past that many commits.
CHECKPOINT_INTERVAL = "10"
TABLE_PROPERTIES = {"delta.logRetentionDuration": LOG_RETENTION,
                    "delta.checkpointInterval": CHECKPOINT_INTERVAL}


def tables() -> list[tuple[str, int]]:
    """Every Delta feature group the pipelines write, as (name, version)."""
    out = [(store.RAW_FG, store.VERSION), (store.FEATURES_FG, store.VERSION),
           (store.TARGETS_FG, store.TARGETS_VERSION), (registry.PROMOTIONS_FG, registry.PROMOTIONS_VERSION)]
    out += [(name, ledger.VERSION) for name in ledger.GROUPS]
    return out


def file_count(fg) -> int | None:
    """Data files the table references (what every reader opens); None if unknown."""
    try:
        state = fg._feature_group_engine._delta_maintenance_state(fg)
        return None if state is None else int(state["active_files"])
    except Exception:  # private helper: never let a report failure stop the upkeep
        return None


def delta_table(fg):
    """The delta-rs table behind a feature group, opened the same way hsfs opens it."""
    from deltalake import DeltaTable
    from hsfs.core.feature_group_engine import FeatureGroupEngine

    engine = FeatureGroupEngine._delta_engine_for(fg)
    return DeltaTable(engine._get_delta_rs_location(),
                      storage_options=engine._get_delta_rs_storage_options())


def set_table_properties(fg, open_table=delta_table) -> bool:
    """Set TABLE_PROPERTIES (log retention, checkpoint interval); True if any had to change."""
    table = open_table(fg)
    current = table.metadata().configuration
    missing = {k: v for k, v in TABLE_PROPERTIES.items() if current.get(k) != v}
    if not missing:
        return False
    table.alter.set_table_properties(missing, raise_if_not_exists=False)
    return True


def _timed(label, fn):
    """Run one upkeep step and print how long it took (each step is a Delta commit over HDFS)."""
    t0 = time.time()
    out = fn()
    print(f"    {label}: {time.time() - t0:.0f} s", flush=True)
    return out


def maintain(fg, report_only: bool, open_table=delta_table) -> dict:
    """Checkpoint first: without one, every open replays the whole commit log, which is
    what made each open take minutes. Then compact, checkpoint the result, prune, vacuum."""
    if report_only:
        return {"files": file_count(fg)}
    t0 = time.time()
    retention_changed = _timed("set table properties", lambda: set_table_properties(fg, open_table))
    _timed("checkpoint", fg.delta_checkpoint)
    _timed("optimize", fg.delta_optimize)
    _timed("checkpoint", fg.delta_checkpoint)
    _timed("cleanup log", fg.delta_cleanup_metadata)
    _timed("vacuum", lambda: fg.delta_vacuum(retention_hours=VACUUM_RETENTION_HOURS))
    return {"files_after": file_count(fg), "retention_changed": retention_changed,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true", help="only print file counts")
    args = parser.parse_args(argv)

    fs = store.HopsworksStore().fs
    failed = []
    for name, version in tables():
        try:
            fg = fs.get_feature_group(name, version=version)
        except Exception as e:
            print(f"{name} v{version}: not found ({type(e).__name__}), skipped")
            continue
        if fg is None or getattr(fg, "time_travel_format", None) != "DELTA":
            print(f"{name} v{version}: not a Delta table, skipped")
            continue
        try:
            result = maintain(fg, args.report)
            print(f"{name} v{version}: " + ", ".join(f"{k} {v}" for k, v in result.items()))
        except Exception as e:  # one table failing must not stop the others
            failed.append(name)
            print(f"{name} v{version}: FAILED ({type(e).__name__}: {str(e)[:300]})")
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
