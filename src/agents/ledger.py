"""Forecast Ledger and agent logs in the Feature Store (brief §6 "proper logging").

| group          | one row per                         | key                                   |
|----------------|-------------------------------------|---------------------------------------|
| forecasts      | metric x issue hour x horizon       | metric, issue_ts, horizon_h           |
| agent_state    | graph run                           | run_id                                |
| alerts         | alert decision (rule x audience,    | run_id, rule, audience                |
|                | plus one "none" row when no alert)  |                                       |
| reports        | weather report                      | run_id                                |
| agent_call_log | LLM call attempt (failures = status | call_id                               |
|                | error/timeout/invalid/fallback)     |                                       |
| drift_log      | drift check                         | run_id, metric, drift_type            |

Every forecast is kept (not only the newest one per target hour), so model drift can be
measured at a fixed horizon. Every row carries the run_id of the graph run that wrote it,
and `written_ts` (whole seconds). Groups are DELTA tables written by append only (no paid
Hopsworks job); writing a key again adds a row, and reads keep the newest one by written_ts.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

GROUPS = {
    "forecasts": (["metric", "issue_ts", "horizon_h"],
                  "Forecast Ledger: every forecast (issue hour, target hour, horizon, metric, value, model)."),
    "agent_state": (["run_id"], "Forecast Ledger: shared LangGraph state saved after every agent run."),
    "alerts": (["run_id", "rule", "audience"], "Alert Agent decisions, including runs with no alert."),
    "reports": (["run_id"], "News-style weather reports written by the Weather Report Agent."),
    "agent_call_log": (["call_id"], "Every LLM call: prompt, response, latency, status. Failed calls = failure log."),
    "drift_log": (["run_id", "metric", "drift_type"], "Every drift check: score, threshold, action taken."),
}
VERSION = 3  # v1 HUDI (a paid Spark job per write), v2 ICEBERG (also a job from GitHub), v3 DELTA
OLD_VERSION = 1
# Fixed columns and types: Hopsworks needs the same schema on every write.
S, I, F = "str", "int", "float"
SCHEMAS = {
    "forecasts": {"run_id": S, "issue_ts": I, "target_ts": I, "horizon_h": I, "metric": S, "value": F,
                  "unit": S, "model_name": S, "model_version": I, "model_family": S},
    "agent_state": {"run_id": S, "run_ts": I, "run_type": S, "status": S, "issue_ts": I,
                    "model_versions": S, "new_alert": I, "report_written": I, "state_json": S},
    "alerts": {"run_id": S, "run_ts": I, "issue_ts": I, "rule": S, "metric": S, "hazard": S, "level": S,
               "value": F, "threshold": F, "peak_ts": I, "audience": S, "message": S, "is_new": I,
               "source": S, "llm_model": S},
    "reports": {"run_id": S, "run_ts": I, "issue_ts": I, "headline": S, "report_text": S,
                "llm_model": S, "used_fallback": I, "trigger": S},
    "agent_call_log": {"call_id": S, "run_id": S, "agent": S, "provider": S, "model": S, "attempt": I,
                       "prompt": S, "response": S, "latency_ms": F, "status": S, "error": S, "called_ts": I},
    "drift_log": {"run_id": S, "run_ts": I, "metric": S, "drift_type": S, "score": F, "threshold": F,
                  "drifted": I, "n": I, "detail": S, "action_taken": S},
}
TIME_COLUMN = {"forecasts": "issue_ts", "agent_state": "run_ts", "alerts": "run_ts", "reports": "run_ts",
               "agent_call_log": "called_ts", "drift_log": "run_ts"}


def prepare(name: str, rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    if df.empty:
        return df
    schema = SCHEMAS[name]
    extra = set(df.columns) - set(schema)
    if extra:
        raise ValueError(f"{name}: unexpected columns {sorted(extra)}")
    out = pd.DataFrame(index=df.index)
    for c, kind in schema.items():
        v = df[c] if c in df else pd.Series([None] * len(df), index=df.index)
        if kind == S:                          # nested values (lists, dicts) are stored as JSON text
            out[c] = v.map(lambda x: json.dumps(x, default=str) if isinstance(x, (dict, list))
                           else ("" if x is None or (isinstance(x, float) and x != x) else str(x)))
        elif kind == I:
            out[c] = pd.to_numeric(v, errors="coerce").fillna(-1).round().astype("int64")
        else:
            out[c] = pd.to_numeric(v, errors="coerce").astype("float64")
    out["written_ts"] = int(time.time())
    return out.reset_index(drop=True)


class Ledger(ABC):
    @abstractmethod
    def write(self, name: str, rows) -> None: ...

    @abstractmethod
    def read(self, name: str, since_ts: int | None = None) -> pd.DataFrame: ...

    def previous_state(self) -> dict | None:
        """State of the newest successful run in the last 3 days (None on the first run)."""
        df = self.read("agent_state", since_ts=int(time.time()) - 3 * 86400)
        if df.empty:
            return None
        df = df[df["status"].isin(["ok", "degraded"])].sort_values("run_ts")
        return json.loads(df["state_json"].iloc[-1]) if len(df) else None


class MemoryLedger(Ledger):
    """Tables in memory; `folder` (optional) also saves them as CSV for local runs."""

    def __init__(self, folder: str | Path | None = None):
        self.tables: dict[str, pd.DataFrame] = {}
        self.folder = Path(folder) if folder else None
        if self.folder:
            for name in GROUPS:
                p = self.folder / f"{name}.csv"
                if p.exists():
                    self.tables[name] = pd.read_csv(p)

    def write(self, name, rows):
        df = prepare(name, rows)
        if df.empty:
            return
        key = GROUPS[name][0]
        old = self.tables.get(name, pd.DataFrame())
        both = pd.concat([old, df], ignore_index=True)
        self.tables[name] = both.drop_duplicates(key, keep="last").reset_index(drop=True)
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.tables[name].to_csv(self.folder / f"{name}.csv", index=False)

    def read(self, name, since_ts=None):
        df = self.tables.get(name, pd.DataFrame()).copy()
        if since_ts is not None and not df.empty:
            df = df[df[TIME_COLUMN[name]] >= since_ts]
        return df


def newest(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """One row per key of group `name`: the most recently written one."""
    if df.empty:
        return df
    key = [k for k in GROUPS[name][0] if k in df.columns]
    if "written_ts" in df.columns:
        df = df.sort_values("written_ts", kind="stable")
    return df.drop_duplicates(subset=key or None, keep="last").reset_index(drop=True)


class HopsworksLedger(Ledger):
    def __init__(self, fs=None, wait: bool = False):
        self._fs, self.wait = fs, wait

    @property
    def fs(self):
        if self._fs is None:
            import hopsworks

            from src.utils.config import get_secret, get_settings

            cfg = get_settings()["hopsworks"]
            project = hopsworks.login(host=cfg["host"], project=cfg["project"],
                                      api_key_value=get_secret("HOPSWORKS_API_KEY"))
            self._fs = project.get_feature_store()
        return self._fs

    def _group(self, name, create):
        if not create:
            try:
                return self.fs.get_feature_group(name, version=VERSION)
            except Exception:  # noqa: BLE001 - not created yet
                return None
        key, description = GROUPS[name]
        return self.fs.get_or_create_feature_group(
            name=name, version=VERSION, primary_key=key, description=description,
            online_enabled=False, time_travel_format="DELTA", stream=False, statistics_config=False)

    def write(self, name, rows):
        df = prepare(name, rows)
        if df.empty:
            return
        fg = self._group(name, create=True)
        for attempt in range(4):                     # the upload channel sometimes drops
            try:
                fg.insert(df, operation="insert")
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    raise
                print(f"[retry] writing {name} failed ({type(e).__name__}); trying again in {15 * 2 ** attempt} s")
                time.sleep(15 * 2 ** attempt)

    def read(self, name, since_ts=None):
        fg = self._group(name, create=False)
        if fg is None:
            return pd.DataFrame()
        col = TIME_COLUMN[name]
        q = fg.select_all()
        if since_ts is not None:
            q = q.filter(getattr(fg, col) >= int(since_ts))
        try:
            return newest(name, q.read())
        except Exception as e:  # noqa: BLE001 - e.g. the group exists but has no data yet
            print(f"[warn] reading {name} failed ({type(e).__name__}: {str(e)[:150]}); treating as empty")
            return pd.DataFrame()


class RecordingLedger(Ledger):
    """Wraps another ledger: keeps a copy of every row written in this run (for the snapshot,
    src/utils/snapshot.py) and survives a Feature Store outage. A write or read that fails is
    reported, the row stays in the copy, and the run goes on."""

    def __init__(self, inner: Ledger, log=print):
        self.inner, self.log = inner, log
        self.rows: dict[str, pd.DataFrame] = {}
        self.failures: list[str] = []

    def write(self, name, rows):
        df = prepare(name, rows)
        if df.empty:
            return
        self.rows[name] = pd.concat([self.rows.get(name, pd.DataFrame()), df], ignore_index=True)
        try:
            self.inner.write(name, rows)
        except Exception as e:  # noqa: BLE001 - Hopsworks down: keep going on the copy
            self.failures.append(f"write {name}: {type(e).__name__}")
            self.log(f"  [fallback] writing {name} to the Feature Store failed ({type(e).__name__}); kept in the snapshot")

    def read(self, name, since_ts=None):
        try:
            return self.inner.read(name, since_ts)
        except Exception as e:  # noqa: BLE001
            self.failures.append(f"read {name}: {type(e).__name__}")
            df = self.rows.get(name, pd.DataFrame())
            return df if since_ts is None or df.empty else df[df[TIME_COLUMN[name]] >= since_ts]

    def tables(self) -> dict[str, list[dict]]:
        return {name: df.to_dict("records") for name, df in self.rows.items()}
