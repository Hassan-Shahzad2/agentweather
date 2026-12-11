"""Drift Agent node: data drift and model drift for every metric, every run (brief §6).

Every check is written to the drift log (not only the drifted ones), so the dashboard can
show scores against thresholds over time. When any check crosses its threshold, the team is
alerted and an extra training run is started (src/monitoring/actions.py, 24 h cooldown).
"""

from __future__ import annotations

import pandas as pd

from src.monitoring import actions
from src.monitoring import drift as Dr


def run(ctx, state) -> tuple[list[dict], str]:
    now = state["run_ts"]
    checks: list[dict] = []
    live = ctx.features.loc[ctx.features.index.max() - pd.Timedelta(days=Dr.LIVE_DAYS):]

    reference = ctx.reference() if ctx.reference else pd.DataFrame()
    if not reference.empty:
        checks += Dr.data_drift(live, reference)

    forecasts = ctx.ledger.read("forecasts", since_ts=now - (Dr.MODEL_DRIFT_DAYS + 2) * 86400)
    errors = Dr.matured_errors(forecasts, ctx.features)
    base = {m: Dr.validation_mae(a.meta) for m, a in ctx.artifacts.items()}
    checks += Dr.model_drift(errors, base, now)

    events = [c for c in checks if c["drifted"]]
    history = ctx.ledger.read("drift_log", since_ts=now - actions.COOLDOWN_S)
    act = ctx.act or actions.act
    action = act(events, history, state["run_id"], now, dry_run=ctx.dry_run)
    rows = [{**c, "run_id": state["run_id"], "run_ts": now, "action_taken": action if c["drifted"] else "none"}
            for c in checks]
    ctx.ledger.write("drift_log", rows)
    drifted = [f"{c['metric']}/{c['drift_type']}" for c in events]
    ctx.log(f"  drift: {len(checks)} checks, drifted: {drifted or 'none'} -> {action}")
    return [{k: c[k] for k in ("metric", "drift_type", "score", "threshold", "drifted", "n")} for c in checks], action
