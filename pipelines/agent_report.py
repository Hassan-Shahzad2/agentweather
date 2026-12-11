"""Agent performance report for the final report: reads the agent logs and writes
reports/agents/summary.json and reports/agents/summary.md.

    python -m pipelines.agent_report            # Feature Store (needs HOPSWORKS_API_KEY)
    python -m pipelines.agent_report --local    # CSV logs from run_agents --local
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from src.monitoring import performance as P

OUT = Path("reports/agents")
DAYS = 60


def load(local: bool) -> dict:
    if local:
        os.environ["AW_DASHBOARD_SOURCE"] = "local"
        from src.dashboard.data import load_local
        return load_local()
    from src.agents.ledger import GROUPS, HopsworksLedger
    from src.eda.load import tidy
    from src.features.store import HopsworksStore

    store = HopsworksStore()
    ledger = HopsworksLedger(fs=store.fs)
    since = int(time.time()) - DAYS * 86400
    logs = {name: ledger.read(name, since_ts=since) for name in GROUPS}
    end = pd.Timestamp.now(tz="UTC").floor("h")
    f = store.read_features(end - pd.Timedelta(days=DAYS + 1), end)
    logs["observed"] = tidy(f) if not f.empty else pd.DataFrame()
    return logs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--local", action="store_true")
    a = p.parse_args(argv)
    summary = P.summarize(load(a.local))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    text = P.markdown(summary)
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
