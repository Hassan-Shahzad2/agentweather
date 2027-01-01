"""Where the dashboard gets its data.

- "hopsworks" (default, used online): the Feature Store only. It reads the agent logs
  (forecasts, alerts, reports, agent_state, agent_call_log, drift_log) and the last days
  of weather_features for the observed values. Nothing is ever written.
- "local" (testing on a PC without keys): the CSV logs from `run_agents --local`
  (data/agents/) and the EDA cache (data/eda/dataset.parquet).

- "snapshot" (automatic fallback): when the Feature Store cannot be read, or the pipeline
  itself has switched to the backup (status.json), the saved copy outside Hopsworks
  (src/utils/snapshot.py): the newest forecast, alerts, report, run state and the recent
  features. Pages then show a notice.

Every page shows when the data was last updated and which source it came from.

The source is chosen with the AW_DASHBOARD_SOURCE environment variable.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from src.agents.ledger import GROUPS, HopsworksLedger, MemoryLedger

DAYS = {"forecasts": 10, "agent_state": 14, "alerts": 14, "reports": 14, "agent_call_log": 7, "drift_log": 30}
OBSERVED_DAYS = 10


def source() -> str:
    return os.getenv("AW_DASHBOARD_SOURCE", "hopsworks").strip().lower()


def load_local(folder: str | Path = "data/agents", cache: str | Path = "data/eda/dataset.parquet") -> dict:
    from src.eda.load import load

    ledger = MemoryLedger(folder)
    out = {name: ledger.read(name) for name in GROUPS}
    path = Path(cache)
    if path.exists():
        full = load("cache", path)
        out["observed"] = full.loc[full.index.max() - pd.Timedelta(days=OBSERVED_DAYS):]
    else:
        out["observed"] = pd.DataFrame()
    return out


def load_hopsworks() -> dict:
    from src.eda.load import tidy
    from src.features.store import HopsworksStore

    store = HopsworksStore()
    ledger = HopsworksLedger(fs=store.fs)          # one login for both
    now = int(time.time())
    out = {name: ledger.read(name, since_ts=now - days * 86400) for name, days in DAYS.items()}
    end = pd.Timestamp.now(tz="UTC").floor("h")
    f = store.read_features(end - pd.Timedelta(days=OBSERVED_DAYS), end)
    out["observed"] = tidy(f) if not f.empty else pd.DataFrame()
    return out


def load_snapshot() -> dict:
    from src.utils import snapshot as SN

    latest = SN.fetch_json("latest.json")
    out = {name: pd.DataFrame(latest.get("tables", {}).get(name, [])) for name in DAYS}
    try:
        f = SN.fetch_parquet("recent_features.parquet")
        f.index = pd.to_datetime(f.index, utc=True)
        out["observed"] = f.loc[f.index.max() - pd.Timedelta(days=OBSERVED_DAYS):]
    except Exception:  # noqa: BLE001
        out["observed"] = pd.DataFrame()
    out["_meta"] = {"source": "snapshot", "snapshot_ts": int(latest.get("written_ts", 0))}
    return out


def model_meta() -> dict:
    """Production model details (family, version, scores, 80 % ranges) from the snapshot that the
    daily training writes; {} when it cannot be read (the pages then simply show no ranges)."""
    if source() == "local":
        return {}
    try:
        from src.utils import snapshot as SN

        return SN.fetch_json("model_meta.json")
    except Exception:  # noqa: BLE001
        return {}


def load_all() -> dict:
    status: dict = {}
    if source() == "local":
        data = load_local()
    else:
        from src.utils import snapshot as SN

        status = SN.read_status()
        if status.get("active_source") == "backup":   # the pipeline itself runs on the backup:
            data = load_snapshot()                     # the copy is newer than the Feature Store
            data["_meta"]["error"] = "pipeline on backup"
        else:
            try:
                data = load_hopsworks()
            except Exception as e:  # noqa: BLE001 - Feature Store down: show the saved copy
                data = load_snapshot()
                data["_meta"]["error"] = type(e).__name__
    data.setdefault("_meta", {"source": "local" if source() == "local" else "hopsworks"})
    data["_meta"]["status"] = status
    data["_meta"]["models"] = model_meta()
    for name, df in data.items():               # Hopsworks may return other int types
        if not isinstance(df, pd.DataFrame):
            continue
        for c in ("run_ts", "issue_ts", "target_ts", "called_ts", "peak_ts", "written_ts"):
            if c in df:
                data[name][c] = pd.to_numeric(df[c], errors="coerce")
    data["_meta"]["last_updated"] = last_updated(data)
    return data


def last_updated(data: dict) -> int | None:
    """Unix time of the newest agent run shown (the forecast's age), or None."""
    runs = data.get("agent_state")
    if isinstance(runs, pd.DataFrame) and not runs.empty and "run_ts" in runs:
        v = pd.to_numeric(runs["run_ts"], errors="coerce").max()
        return int(v) if pd.notna(v) else None
    return None
