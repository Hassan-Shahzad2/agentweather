"""Live inference for the dashboard's "Run now" button: the models and the four agents, now.

1. Fetch the newest data from the APIs and compute the features (the hourly pipeline's code,
   with an in-memory store: nothing is written to Hopsworks).
2. Add them to the recent feature history from the snapshot (the LSTM reads 72 hours, SARIMAX
   about 30 days) and load the production models from the snapshot (src/utils/snapshot.py).
3. Run the LangGraph graph (Forecast, Alert, Drift, Weather Report) with an in-memory ledger
   and no actions (no GitHub issue, no retraining).

The official record stays with the hourly pipeline; a live run is shown, not saved.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pandas as pd


def run_live(log=print) -> dict:
    from pipelines.feature_pipeline import run as feature_run
    from src.agents import graph as G
    from src.agents.ledger import MemoryLedger
    from src.eda.load import tidy
    from src.features.store import MemoryStore
    from src.training.registry import LocalRegistry
    from src.utils import snapshot as SN

    t0 = time.time()
    os.environ.setdefault("AW_HTTP_RETRIES", "1")
    keyed = bool(os.getenv("OPENWEATHER_API_KEY")) and bool(os.getenv("AQICN_TOKEN"))
    log("Fetching the newest weather and air-quality data…")
    fresh, fetch_error = None, ""
    try:
        fresh = tidy(feature_run(MemoryStore(), keyed=keyed))
    except Exception as e:  # noqa: BLE001 - e.g. a free API's daily limit: use the newest stored hour
        fetch_error = f"{type(e).__name__}: {str(e)[:160]}"
        log("Could not fetch new data right now; forecasting from the newest stored hour instead.")
    log("Loading the production models…")
    history = SN.fetch_parquet("recent_features.parquet")
    history.index = pd.to_datetime(history.index, utc=True)
    features = SN.merge_features(history, fresh) if fresh is not None else history
    registry = LocalRegistry(SN.fetch_models(Path(tempfile.mkdtemp()) / "registry"))
    log("Running the Forecast, Alert, Drift and Weather Report agents…")
    ledger = MemoryLedger()
    ctx = G.Context(ledger=ledger, registry=registry, features=features, dry_run=True, previous={},
                    log=lambda *a: None)
    final = G.run(ctx, forced_type="daily")
    return {"final": final, "forecasts": ledger.read("forecasts"), "alerts": ledger.read("alerts"),
            "reports": ledger.read("reports"), "agent_call_log": ledger.read("agent_call_log"),
            "observed": features, "seconds": time.time() - t0, "keyed": keyed, "fetch_error": fetch_error,
            "finished_ts": int(time.time())}
