"""Where the dashboard gets its data.

- "hopsworks" (default, used online): the Feature Store only. It reads the agent logs
  (forecasts, alerts, reports, agent_state, agent_call_log, drift_log) and the last days
  of weather_features for the observed values. Nothing is ever written.
- "local" (testing on a PC without keys): the CSV logs from `run_agents --local`
  (data/agents/) and the EDA cache (data/eda/dataset.parquet).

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


def load_all() -> dict:
    data = load_local() if source() == "local" else load_hopsworks()
    for name, df in data.items():               # Hopsworks may return other int types
        for c in ("run_ts", "issue_ts", "target_ts", "called_ts", "peak_ts", "written_ts"):
            if c in df:
                data[name][c] = pd.to_numeric(df[c], errors="coerce")
    return data
