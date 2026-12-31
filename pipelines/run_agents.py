"""Run the agent graph once: Forecast -> Alert -> Drift -> (Weather Report).

    python -m pipelines.run_agents                       # GitHub Actions / real run (Hopsworks)
    python -m pipelines.run_agents --dry-run             # no GitHub issue, no retraining request
    python -m pipelines.run_agents --run-type daily      # force the daily weather report
    python -m pipelines.run_agents --local               # offline: EDA cache, local registry,
                                                         # ledger as CSV files in data/agents/
    python -m pipelines.run_agents --local --force-hazard  # test: hazardous forecast -> alerts + report

If the Feature Store or the Model Registry cannot be reached, the run uses the saved snapshot
instead (src/utils/snapshot.py): the last 40 days of features and the production models. Its
results are kept in the snapshot too, so the dashboard can still show them, and its agent rows
wait in `pending_ledger.json` until a later run can write them to the Feature Store.

The run type is "daily" when the last weather report is older than 20 hours, so the daily
report still comes even when GitHub skips or delays scheduled runs.
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from src.agents import forecast as F
from src.agents import graph as G
from src.agents.ledger import HopsworksLedger, MemoryLedger, RecordingLedger
from src.monitoring import drift as Dr


def hopsworks_sources():
    from pipelines.feature_pipeline import utc_hour
    from src.eda.load import tidy
    from src.features.store import HopsworksStore

    store = HopsworksStore()
    end = utc_hour(pd.Timestamp.now(tz="UTC"))
    features = tidy(store.read_features(end - pd.Timedelta(days=F.HISTORY_DAYS), end))

    def reference(arts) -> pd.DataFrame:
        start, train_end = train_window(arts)
        parts = [store.read_features(a, b) for a, b in Dr.reference_windows(features.index.max(), start, train_end)]
        parts = [p for p in parts if not p.empty]
        return tidy(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()
    return features, reference


def cache_sources():
    from src.eda.load import load

    full = load("cache")
    features = full.loc[full.index.max() - pd.Timedelta(days=F.HISTORY_DAYS):]

    def reference(arts) -> pd.DataFrame:
        start, train_end = train_window(arts)
        return Dr.seasonal_reference(full.loc[start:], features.index.max(), train_end)
    return features, reference


def snapshot_sources():
    """Fallback when Hopsworks is down: features, models and the last run from the snapshot."""
    import tempfile
    from pathlib import Path

    from src.training.registry import LocalRegistry
    from src.utils import snapshot as SN

    features = SN.fetch_parquet("recent_features.parquet")
    features.index = pd.to_datetime(features.index, utc=True)
    registry = LocalRegistry(SN.fetch_models(Path(tempfile.mkdtemp()) / "registry"))
    ledger = MemoryLedger()
    try:
        for name, records in SN.fetch_json("latest.json").get("tables", {}).items():
            ledger.tables[name] = pd.DataFrame(records)
    except Exception as e:  # noqa: BLE001 - no previous run saved: start fresh
        print(f"  [fallback] no saved run state ({type(e).__name__})")
    return features, registry, ledger


def save_snapshot(features: pd.DataFrame, ledger: RecordingLedger, source: str) -> None:
    from src.utils import snapshot as SN

    SN.publish({"recent_features.parquet": SN.parquet_bytes(features),
                "latest.json": SN.json_bytes({"source": source, "written_ts": int(time.time()),
                                              "tables": ledger.tables()})})


def sync_pending(inner, log=print) -> None:
    """Hopsworks works again: write the agent rows saved while it was down, then clear them."""
    from src.utils import snapshot as SN

    try:
        pending = SN.fetch_json(SN.PENDING)
    except Exception:  # noqa: BLE001 - nothing saved
        return
    if not any(pending.values()):
        return
    for name, rows in pending.items():
        if rows:
            inner.write(name, [{k: v for k, v in r.items() if k != "written_ts"} for r in rows])
            log(f"  [sync] wrote {len(rows)} saved {name} rows to the Feature Store")
    SN.publish({SN.PENDING: SN.json_bytes({})}, log=log)


def keep_pending(ledger: RecordingLedger, log=print) -> None:
    """Hopsworks down: add this run's agent rows to the ones waiting for the Feature Store."""
    from src.utils import snapshot as SN

    try:
        old = SN.fetch_json(SN.PENDING)
    except Exception:  # noqa: BLE001
        old = {}
    SN.publish({SN.PENDING: SN.json_bytes(SN.add_pending(old, ledger.tables()))}, log=log)


def train_window(arts) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Training period shared by the production models (the oldest end, to be safe)."""
    wins = [a.meta.get("train_window") for a in arts.values() if a.meta.get("train_window")]
    if not wins:
        from src.features.split import bounds
        return bounds()["train"]
    return (min(pd.Timestamp(w[0]) for w in wins), min(pd.Timestamp(w[1]) for w in wins))


def force_hazard(ctx: G.Context) -> None:
    """Test hook: make the next 24 hours hazardous (smog, heat, wind) after forecasting."""
    original = F.as_table

    def hazardous(rows):
        t = original(rows)
        for col, value in {"aqi_us": 320.0, "temp_c": 46.0, "wind_speed_ms": 18.0}.items():
            if col in t:
                t[col] = t[col].clip(lower=value)
        if {"temp_c", "humidity_pct"} <= set(t.columns):
            t["heat_index_c"] = F.heat_index_c(t["temp_c"], t["humidity_pct"])
        return t
    F.as_table = hazardous
    G.F.as_table = hazardous


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather agent graph")
    p.add_argument("--local", action="store_true", help="EDA cache + local registry + CSV ledger")
    p.add_argument("--run-type", choices=["hourly", "daily"])
    p.add_argument("--dry-run", action="store_true", help="no GitHub issue and no retraining request")
    p.add_argument("--force-hazard", action="store_true", help="test: hazardous forecast")
    p.add_argument("--wait", action="store_true", help="wait for Hopsworks write jobs")
    a = p.parse_args(argv)
    t0 = time.time()
    if a.local:
        from src.training.registry import LocalRegistry

        features, ref = cache_sources()
        registry, ledger = LocalRegistry(), MemoryLedger("data/agents")
    else:
        from src.training.registry import HopsworksRegistry

        try:
            features, ref = hopsworks_sources()
            registry, ledger, source = HopsworksRegistry(), HopsworksLedger(wait=a.wait), "hopsworks"
        except Exception as e:  # noqa: BLE001 - Feature Store or Model Registry down
            print(f"[fallback] Hopsworks unreachable ({type(e).__name__}: {str(e)[:150]}); "
                  "using the saved snapshot (models and recent features)")
            features, registry, ledger = snapshot_sources()
            ref, source = (lambda arts: pd.DataFrame()), "snapshot"
        inner = ledger
        ledger = RecordingLedger(ledger)
    print(f"Features: {len(features)} hours up to {features.index.max()} (UTC)")
    ctx = G.Context(ledger=ledger, registry=registry, features=features, dry_run=a.dry_run or a.local)
    ctx.reference = lambda: ref(ctx.artifacts)
    if a.force_hazard:
        force_hazard(ctx)
    final = G.run(ctx, forced_type=a.run_type)
    print(f"Run {final['run_id']}: status {final['status']}, {len(final.get('forecasts', {}))} metrics forecast, "
          f"alerts {final.get('active_alerts') or 'none'}, report {'yes' if final.get('report_written') else 'no'}, "
          f"LLM calls {final.get('llm_calls', 0)} ({final.get('llm_failures', 0)} failed), "
          f"{time.time() - t0:.0f} s")
    for e in final.get("errors", []):
        print(f"  [error] {e}")
    if not a.local:
        save_snapshot(features, ledger, source)
        if source == "snapshot" or ledger.failures:
            keep_pending(ledger)
        else:
            try:
                sync_pending(inner)
            except Exception as e:  # noqa: BLE001 - try again next run
                print(f"  [sync] saved agent rows not written yet ({type(e).__name__}); will retry")
    return 1 if final["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
