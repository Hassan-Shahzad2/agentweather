"""Hopsworks Feature Store: the feature groups and the rules for writing them.

All groups are DELTA tables written by APPEND only; every read keeps the newest row per key
(NEWEST_BY). That gives the same result as an upsert, without paying for a Spark job.

raw_observations (version 4): every value exactly as a source sent it, in "long" form
  key: city + source + variable + ts (observed hour)  -> one row per value, never duplicated
  columns: time (event time), observed_at, fetched_at, fetched_ts, value (number), value_str (text)
  Live-only snapshots (OpenWeather current weather, AQICN) cannot be fetched again later, so
  they are written ONCE and never overwritten. Re-fetchable sources: the latest fetch wins.

weather_features (version 4): one row per hour, everything the models need
  key: city + ts (hour start, Unix seconds)            -> one row per hour after reading
  event time: time (UTC). Re-running an hour adds a newer row, and reads return only that one.

weather_targets (version 3): same key, the values at t + 24 h.

The key is NEVER the city alone: then every hour would have the same key and overwrite the
previous one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from src.utils.config import get_secret, get_settings

# Versions: v1 -> v2 fixed a HUDI merge crash (date-time precombine key). v4 (targets v3,
# Feature View v3) switches the table format from HUDI to DELTA to save compute: every HUDI
# write started a paid Spark job on Hopsworks, while DELTA tables are written straight from the
# Python client (delta-rs), with no job at all. (v3 tried ICEBERG, but Hopsworks routes ICEBERG
# writes from external clients like GitHub Actions through the same paid job.) docs/ISSUES.md.
RAW_FG, FEATURES_FG, VERSION = "raw_observations", "weather_features", 4
TARGETS_FG, TARGETS_VERSION = "weather_targets", 3
TRAINING_VIEW, TRAINING_VIEW_VERSION = "weather_training", 3
# The HUDI versions the data is copied from (pipelines/migrate_delta.py).
OLD_VERSIONS = {"raw_observations": 2, "weather_features": 2, "weather_targets": 1}
GROUP_VERSIONS = {RAW_FG: VERSION, FEATURES_FG: VERSION, TARGETS_FG: TARGETS_VERSION}
SNAPSHOT_SOURCES = {"owm_weather", "aqicn"}
RAW_KEY = ["city", "source", "variable", "ts"]
FEATURE_KEY = ["city", "ts"]
META = {"source", "observed_at", "fetched_at"}
TABLE_FORMAT = "DELTA"
# Writes only APPEND rows (cheap: no read of the table). A key written again (a re-run hour, a
# later fetch) therefore has several rows; every read keeps the newest one, by this column.
NEWEST_BY = {RAW_FG: (RAW_KEY, "fetched_ts"), FEATURES_FG: (FEATURE_KEY, "computed_ts"),
             TARGETS_FG: (FEATURE_KEY, "computed_ts")}
INT_FEATURES = {"ts", "computed_ts", "target_rain_occurred", "hour_local", "day_of_week", "day_of_month", "month", "is_weekend", "rain_occurred"}


def city_name() -> str:
    return get_settings()["city"]["name"]


def unix_seconds(t: pd.Series) -> pd.Series:
    """UTC timestamps -> whole Unix seconds (works for any pandas time resolution)."""
    t = pd.to_datetime(t, utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def hour_ts(t: pd.Series) -> pd.Series:
    """UTC timestamps -> hour start in Unix seconds (the key column `ts`)."""
    return unix_seconds(pd.to_datetime(t, utc=True).dt.floor("h"))


# ---------- raw tables <-> long rows ----------

def newest_rows(df: pd.DataFrame, key: list[str], order: str) -> pd.DataFrame:
    """One row per key: the one with the largest `order` value (the latest write wins).

    Works on a subset of columns too (e.g. only the key): then plain duplicates are dropped."""
    if df.empty:
        return df
    key = [k for k in key if k in df.columns]
    if order in df.columns:
        df = df.sort_values(order, kind="stable")
    return df.drop_duplicates(subset=key or None, keep="last").reset_index(drop=True)


def to_raw_long(frames: list[pd.DataFrame], city: str) -> pd.DataFrame:
    """Raw source tables (one column per variable) -> long rows (one row per value)."""
    parts = []
    for f in frames:
        if f is None or f.empty:
            continue
        values = [c for c in f.columns if c not in META]
        long = f.melt(id_vars=["source", "observed_at", "fetched_at"], value_vars=values,
                      var_name="variable", value_name="raw")
        long["observed_at"] = pd.to_datetime(long["observed_at"], utc=True)
        long["fetched_at"] = pd.to_datetime(long["fetched_at"], utc=True)
        num = pd.to_numeric(long["raw"], errors="coerce")
        long["value"] = num.astype(float)
        long["value_str"] = np.where(num.isna() & long["raw"].notna(), long["raw"].astype(str), "")
        parts.append(long.drop(columns="raw"))
    cols = ["city", "source", "variable", "ts", "time", "observed_at", "fetched_at", "fetched_ts",
            "value", "value_str"]
    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts, ignore_index=True)
    out["city"] = city
    out["time"] = out["observed_at"].dt.floor("h")
    out["ts"] = hour_ts(out["observed_at"])
    out["fetched_ts"] = unix_seconds(out["fetched_at"])
    # Same source, variable and hour twice: keep the latest observation.
    out = out.sort_values(["observed_at", "fetched_at"]).drop_duplicates(RAW_KEY, keep="last")
    return out[cols].reset_index(drop=True)


def from_raw_long(long: pd.DataFrame, order: list[str]) -> list[pd.DataFrame]:
    """Long rows -> one raw table per source (wide), in the given source order."""
    if long is None or long.empty:
        return []
    long = long.copy()
    long["observed_at"] = pd.to_datetime(long["observed_at"], utc=True)
    long["fetched_at"] = pd.to_datetime(long["fetched_at"], utc=True)
    long["cell"] = long["value"].where(long["value"].notna(), long["value_str"].where(long["value_str"] != ""))
    frames = []
    for source in order + sorted(set(long["source"]) - set(order)):
        part = long[long["source"] == source]
        if part.empty:
            continue
        # One row per observation time; per variable the newest non-empty value wins.
        part = part.sort_values("fetched_at")
        wide = part.groupby(["observed_at", "variable"])["cell"].last().unstack("variable")
        wide = wide.reindex(columns=sorted(part["variable"].unique()))   # keep all-empty variables
        wide.columns.name = None
        wide.insert(0, "fetched_at", part.groupby("observed_at")["fetched_at"].max())
        wide = wide.reset_index()
        wide.insert(0, "source", source)
        frames.append(wide)
    return frames


def new_raw_rows(fresh: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Rows to write: everything fresh, except snapshot values that are already stored."""
    if stored is None or stored.empty or fresh.empty:
        return fresh
    known = set(map(tuple, stored.loc[stored["source"].isin(SNAPSHOT_SOURCES), RAW_KEY].astype(str).values))
    is_snap = fresh["source"].isin(SNAPSHOT_SOURCES)
    seen = fresh[RAW_KEY].astype(str).apply(tuple, axis=1).isin(known)
    return fresh[~(is_snap & seen)].reset_index(drop=True)


def merge_raw(stored: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Stored + fresh rows, one per key: snapshots keep the stored (first) row, others the fresh one."""
    both = pd.concat([d for d in (stored, fresh) if d is not None and not d.empty], ignore_index=True)
    if both.empty:
        return both
    both["_fresh"] = [0] * (0 if stored is None else len(stored)) + [1] * len(fresh)
    both["_keep"] = np.where(both["source"].isin(SNAPSHOT_SOURCES), -both["_fresh"], both["_fresh"])
    both = both.sort_values("_keep").drop_duplicates(RAW_KEY, keep="last")
    return both.drop(columns=["_fresh", "_keep"]).reset_index(drop=True)


# ---------- feature rows ----------

def to_feature_rows(df: pd.DataFrame, city: str, columns: list[str]) -> pd.DataFrame:
    """Hourly table (index = UTC hour) -> rows for weather_features with a fixed schema.

    Every run writes exactly `columns` with the same types, even if a source was down,
    because Hopsworks rejects inserts whose schema changes.
    """
    out = df.reindex(columns=columns).copy()
    stamps = [c for c in out.columns if pd.api.types.is_datetime64_any_dtype(out[c])]  # e.g. target_time
    out.index.name = "time"
    out = out.reset_index()
    out.insert(0, "city", city)
    out.insert(1, "ts", hour_ts(out["time"]))
    # When this row was computed: on a re-run the newer row wins in Hopsworks.
    out.insert(3, "computed_ts", int(pd.Timestamp.now(tz="UTC").timestamp()))
    for c in out.columns:
        if c in ("city", "time") or c in stamps:
            continue
        if c.endswith("_fill"):
            out[c] = out[c].fillna("").astype(str)
        elif c in INT_FEATURES or c.endswith("_imputed"):
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype("int64")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


# ---------- stores ----------

class Store(ABC):
    @abstractmethod
    def read_raw(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    @abstractmethod
    def write_raw(self, rows: pd.DataFrame) -> None: ...

    @abstractmethod
    def write_features(self, rows: pd.DataFrame) -> None: ...

    @abstractmethod
    def read_features(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    @abstractmethod
    def write_targets(self, rows: pd.DataFrame) -> None: ...

    @abstractmethod
    def read_targets(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    def ensure_training_view(self, label_columns: list[str], extra_columns: list[str]):
        """Create the training Feature View if the store supports it (no-op by default)."""
        return None

    def stored_hours(self, start: pd.Timestamp, end: pd.Timestamp) -> set[int]:
        """Hours (ts) between start and end that already have a feature row."""
        f = self.read_features(start, end)
        return set(f["ts"].astype("int64")) if not f.empty else set()

    def stored_target_hours(self, start: pd.Timestamp, end: pd.Timestamp) -> set[int]:
        """Issue hours (ts) between start and end that already have a target row."""
        t = self.read_targets(start, end)
        return set(t["ts"].astype("int64")) if not t.empty else set()


class MemoryStore(Store):
    """Same behaviour as Hopsworks (upsert by key), kept in memory. Used by the tests."""

    def __init__(self):
        self.raw = pd.DataFrame()
        self.features = pd.DataFrame()
        self.targets = pd.DataFrame()

    @staticmethod
    def _upsert(table, rows, key):
        if rows.empty:
            return table
        both = pd.concat([table, rows], ignore_index=True) if not table.empty else rows.copy()
        return both.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)

    @staticmethod
    def _window(table, start, end):
        if table.empty:
            return table
        a, b = int(pd.Timestamp(start).timestamp()), int(pd.Timestamp(end).timestamp())
        return table[(table["ts"] >= a) & (table["ts"] <= b)].reset_index(drop=True)

    def read_raw(self, start, end):
        return self._window(self.raw, start, end)

    def write_raw(self, rows):
        self.raw = self._upsert(self.raw, rows, RAW_KEY)

    def write_features(self, rows):
        self.features = self._upsert(self.features, rows, FEATURE_KEY)

    def read_features(self, start, end):
        return self._window(self.features, start, end)

    def write_targets(self, rows):
        self.targets = self._upsert(self.targets, rows, FEATURE_KEY)

    def read_targets(self, start, end):
        return self._window(self.targets, start, end)


class HopsworksStore(Store):
    """The real Feature Store. Logs in once, on first use, with HOPSWORKS_API_KEY."""

    def __init__(self, wait: bool = False, retries: int = 3, backoff: float = 15.0, sleep=None):
        self._fs = None
        self._project = None
        self.wait = wait  # True: block until Hopsworks has finished writing (slower)
        self.retries, self.backoff = retries, backoff
        self._sleep = sleep or __import__("time").sleep

    @property
    def fs(self):
        if self._fs is None:
            import hopsworks  # imported here so tests and dry runs work without logging in

            cfg = get_settings()["hopsworks"]
            project = hopsworks.login(host=cfg["host"], project=cfg["project"],
                                      api_key_value=get_secret("HOPSWORKS_API_KEY"))
            self._project = project
            self._fs = project.get_feature_store()
        return self._fs

    def _print_job_error(self, name: str) -> None:
        """Print the error part of the failed Hopsworks write job, so it shows in the GitHub log.

        Best effort: any problem here is ignored, the original error is raised anyway.
        """
        try:
            job = self._project.get_job_api().get_job(
                f"{name}_{GROUP_VERSIONS[name]}_offline_fg_materialization")
            runs = job.get_executions()
            failed = [e for e in runs if str(e.final_status).upper() == "FAILED"] or runs
            last = max(failed, key=lambda e: str(e.submission_time))
            print(f"--- Hopsworks job log ({name}, execution {last.id}, submitted "
                  f"{last.submission_time}, {last.final_status}) ---")
            for label, path in zip(("stdout", "stderr"), last.download_logs()):
                if not path:
                    continue
                lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
                keep = [ln for ln in lines
                        if any(w in ln for w in (" ERROR ", "Exception", "Caused by", "Error:"))]
                print(f"[{label}] {len(lines)} lines, error lines:")
                print("\n".join(ln[:400] for ln in keep[:40]) or "(none)")
                print(f"[{label}] last 15 lines:")
                print("\n".join(ln[:400] for ln in lines[-15:]))
        except Exception as e:  # noqa: BLE001
            print(f"(could not read the Hopsworks job log: {type(e).__name__}: {e})")

    def _group(self, name, key, description, create: bool):
        version = GROUP_VERSIONS[name]
        if not create:
            return self.fs.get_feature_group(name, version=version)  # None if it does not exist yet
        # DELTA + stream=False: the client writes the table itself (delta-rs) and Hopsworks starts
        # no Spark job, which costs compute budget. delta-rs only installs on Linux and Apple-chip
        # Macs, so writes run on GitHub Actions; on Windows use --dry-run (reads work everywhere).
        return self.fs.get_or_create_feature_group(
            name=name, version=version, primary_key=key, event_time="time",
            description=description, online_enabled=False, time_travel_format=TABLE_FORMAT,
            stream=False, statistics_config=False)

    def _read(self, name, start, end, columns: list[str] | None = None):
        fg = self._group(name, None, None, create=False)
        if fg is None:
            return pd.DataFrame()
        a, b = int(pd.Timestamp(start).timestamp()), int(pd.Timestamp(end).timestamp())
        query = fg.select(columns) if columns else fg.select_all()
        df = query.filter((fg.ts >= a) & (fg.ts <= b)).read()
        key, order = NEWEST_BY[name]
        df = newest_rows(df, key, order)
        for c in ("time", "observed_at", "fetched_at"):
            if c in df:
                df[c] = pd.to_datetime(df[c], utc=True)
        return df

    def _write(self, name, key, description, rows):
        if rows.empty:
            return
        rows = newest_rows(rows, *NEWEST_BY[name])
        fg = self._group(name, key, description, create=True)
        # A write sometimes fails on the network. Retrying is safe: rows are appended, and a
        # row sent twice is harmless because reads keep only the newest row per key.
        for attempt in range(self.retries + 1):
            try:
                fg.insert(rows, operation="insert")
                return
            except Exception as e:  # noqa: BLE001 - the client raises several error types
                # A failed Hopsworks job is not a network hiccup: retrying repeats the same
                # failure. Only upload problems are retried.
                if "JobExecution" in type(e).__name__:
                    self._print_job_error(name)
                    raise
                if attempt == self.retries:
                    raise
                wait = self.backoff * (2 ** attempt)
                print(f"[retry] writing {name} failed ({type(e).__name__}: {str(e)[:120]}); "
                      f"trying again in {wait:.0f} s")
                self._sleep(wait)

    def read_raw(self, start, end):
        return self._read(RAW_FG, start, end)

    def write_raw(self, rows):
        self._write(RAW_FG, RAW_KEY, "Raw values from every source, one row per value "
                    "(city, source, variable, observed hour). Snapshots are written once.", rows)  # same key twice: the later fetch wins

    def write_features(self, rows):
        self._write(FEATURES_FG, FEATURE_KEY, "Hourly fused, imputed and engineered features "
                    "for Lahore (UTC), one row per hour.", rows)

    def read_features(self, start, end):
        return self._read(FEATURES_FG, start, end)

    def stored_hours(self, start, end):
        f = self._read(FEATURES_FG, start, end, columns=["ts"])  # only the key: fast
        return set(f["ts"].astype("int64")) if not f.empty else set()

    def stored_target_hours(self, start, end):
        t = self._read(TARGETS_FG, start, end, columns=["ts"])
        return set(t["ts"].astype("int64")) if not t.empty else set()

    def write_targets(self, rows):
        self._write(TARGETS_FG, FEATURE_KEY, "24-hours-ahead targets for each issue hour t: "
                    "target_<metric> = metric at t + 24 h, with imputation flags. The newest 24 "
                    "hours have no row (forecast only).", rows)

    def read_targets(self, start, end):
        return self._read(TARGETS_FG, start, end)

    def ensure_training_view(self, label_columns: list[str], extra_columns: list[str]):
        """Feature View joining weather_features with weather_targets on (city, ts).

        Inner join: only hours that have a target, so forecast-only hours never reach training.
        """
        fv = self.fs.get_feature_view(TRAINING_VIEW, version=TRAINING_VIEW_VERSION)
        if fv is not None:
            return fv
        features = self._group(FEATURES_FG, None, None, create=False)
        targets = self._group(TARGETS_FG, None, None, create=False)
        if features is None or targets is None:
            raise RuntimeError("weather_features and weather_targets must exist before the Feature View")
        query = features.select_all().join(targets.select(label_columns + extra_columns),
                                           on=FEATURE_KEY, join_type="inner")
        return self.fs.get_or_create_feature_view(
            name=TRAINING_VIEW, version=TRAINING_VIEW_VERSION, query=query, labels=label_columns,
            description="Training data: hourly features at issue time t joined with the targets "
                        "at t + 24 h. Forecast-only hours (no target yet) are excluded.")
