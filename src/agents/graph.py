"""The agent layer: ONE LangGraph graph, four agent nodes, one shared state (brief §6).

    forecast -> alert -> drift -> weather_report -> END

The Weather Report Agent writes after every forecast, so the report never falls behind the
numbers on the dashboard. Its trigger is logged: "new alert", "daily" (the daily edition, when
the last one is older than 20 hours) or "hourly update".

The shared state is saved to the Forecast Ledger (`agent_state`) at the end of every run and
loaded at the start of the next one: GitHub Actions runners are wiped after each run, so an
in-memory checkpointer would not survive. The previous state tells the Alert Agent which
alerts are new and the graph when the last daily report was written.

Data that is too big for the saved state (feature tables, models, ledger access) lives in a
Context object that the nodes share; the state holds what must be remembered and logged.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Callable, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from src.agents import alerts as A
from src.agents import forecast as F
from src.agents import llm
from src.agents import report as R
from src.agents.ledger import Ledger

DAILY_EVERY_S = 20 * 3600     # a daily report is due when the last one is older than 20 h


class AgentState(TypedDict, total=False):
    run_id: str
    run_ts: int
    run_type: str                 # hourly | daily
    issue_ts: int                 # newest feature hour (forecast origin)
    model_versions: dict
    forecasts: dict               # metric -> list of 24 values (t + 1 ... t + 24)
    alerts: list                  # active rule hits
    active_alerts: list           # rule ids, compared with the next run
    new_alert: bool
    report_headline: str
    report_written: bool
    last_report_ts: int
    drift: list                   # one entry per check
    drift_action: str
    errors: list
    llm_calls: int
    llm_failures: int


@dataclass
class Context:
    ledger: Ledger
    registry: object
    features: pd.DataFrame                       # recent hourly features (UTC index)
    reference: Callable[[], pd.DataFrame] | None = None   # seasonal reference loader (drift)
    previous: dict | None = None
    dry_run: bool = False
    call: Callable = llm.call
    act: Callable | None = None
    log: Callable = print
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    artifacts: dict = field(default_factory=dict)


def _errors(state, msg):
    return list(state.get("errors", [])) + [msg]


def _log_calls(ctx: Context, state: AgentState, calls: list[dict]) -> dict:
    if calls:
        ctx.ledger.write("agent_call_log", calls)
    failed = sum(c["status"] != "ok" for c in calls)
    for c in calls:
        if c["status"] not in ("ok", "fallback"):
            ctx.log(f"  [llm] {c['agent']} {c['model']} attempt {c.get('attempt')}: {c['status']}: {c['error'][:160]}")
    return {"llm_calls": state.get("llm_calls", 0) + len(calls),
            "llm_failures": state.get("llm_failures", 0) + failed}


def build(ctx: Context):
    def forecast_node(state: AgentState) -> dict:
        rows, versions, errors = F.run(ctx.features, ctx.registry, state["run_id"], log=ctx.log, artifacts=ctx.artifacts)
        ctx.ledger.write("forecasts", rows)
        ctx.table = F.as_table(rows)
        series = {m: [r["value"] for r in rows if r["metric"] == m] for m in versions}
        issue = int(ctx.features.index.max().timestamp())
        return {"issue_ts": issue, "model_versions": versions, "forecasts": series,
                "errors": list(state.get("errors", [])) + errors}

    def alert_node(state: AgentState) -> dict:
        if ctx.table.empty:
            return {"alerts": [], "active_alerts": [], "new_alert": False,
                    "errors": _errors(state, "alert: no forecast to check")}
        rows, hits, new, calls = A.run(ctx.table, ctx.previous, state["run_id"], state["run_ts"],
                                       state["issue_ts"], call=ctx.call)
        ctx.ledger.write("alerts", rows)
        ctx.log(f"  alerts: {[h['id'] for h in hits] or 'none'} (new: {new})")
        return {"alerts": [{k: h[k] for k in ("id", "metric", "level", "hazard", "value", "threshold", "peak_ts")}
                           for h in hits],
                "active_alerts": [h["id"] for h in hits], "new_alert": new, **_log_calls(ctx, state, calls)}

    def drift_node(state: AgentState) -> dict:
        from src.agents import drift_agent

        try:
            checks, action = drift_agent.run(ctx, state)
        except Exception as e:  # noqa: BLE001 - drift must not stop the forecasts and alerts
            return {"drift": [], "drift_action": "check failed",
                    "errors": _errors(state, f"drift: {type(e).__name__}: {e}"[:300])}
        return {"drift": checks, "drift_action": action}

    def report_node(state: AgentState) -> dict:
        trigger = ("new alert" if state.get("new_alert") else
                   "daily" if state.get("run_type") == "daily" else "hourly update")
        hits = [dict(h, stat=next(r["stat"] for r in A.rules() if r["id"] == h["id"])) for h in state.get("alerts", [])]
        row, calls = R.run(ctx.table, hits, state["run_id"], state["run_ts"], state["issue_ts"], trigger, call=ctx.call)
        ctx.ledger.write("reports", [row])
        ctx.log(f"  report ({trigger}, {row['llm_model']}): {row['headline']}")
        edition = trigger in ("new alert", "daily")       # the daily clock counts full editions only
        return {"report_headline": row["headline"], "report_written": True,
                "last_report_ts": state["run_ts"] if edition else state.get("last_report_ts", 0),
                **_log_calls(ctx, state, calls)}

    def wants_report(state: AgentState) -> str:
        if ctx.table.empty:
            return "end"
        return "weather_report"

    g = StateGraph(AgentState)
    g.add_node("forecast", forecast_node)
    g.add_node("alert", alert_node)
    g.add_node("drift", drift_node)
    g.add_node("weather_report", report_node)
    g.set_entry_point("forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "drift")
    g.add_conditional_edges("drift", wants_report, {"weather_report": "weather_report", "end": END})
    g.add_edge("weather_report", END)
    return g.compile()


def run_type(previous: dict | None, now_ts: int, forced: str | None = None) -> str:
    if forced:
        return forced
    last = (previous or {}).get("last_report_ts")
    return "daily" if not last or now_ts - int(last) >= DAILY_EVERY_S else "hourly"


def run(ctx: Context, forced_type: str | None = None) -> AgentState:
    now = int(time.time())
    ctx.previous = ctx.previous if ctx.previous is not None else ctx.ledger.previous_state()
    state: AgentState = {"run_id": f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))}-{uuid.uuid4().hex[:6]}",
                         "run_ts": now, "run_type": run_type(ctx.previous, now, forced_type), "errors": [],
                         "llm_calls": 0, "llm_failures": 0, "report_written": False,
                         "last_report_ts": (ctx.previous or {}).get("last_report_ts", 0)}
    ctx.log(f"Agent run {state['run_id']} ({state['run_type']})")
    status = "ok"
    try:
        final = build(ctx).invoke(state)
    except Exception as e:  # noqa: BLE001 - the failed run is still saved, then re-raised
        final = {**state, "errors": _errors(state, f"graph: {type(e).__name__}: {e}"[:300])}
        status = "failed"
        traceback.print_exc()
    if status == "ok" and (final.get("errors") or not final.get("forecasts")):
        status = "degraded" if final.get("forecasts") else "failed"
    ctx.ledger.write("agent_state", [{
        "run_id": final["run_id"], "run_ts": final["run_ts"], "run_type": final["run_type"], "status": status,
        "issue_ts": final.get("issue_ts"), "model_versions": final.get("model_versions", {}),
        "new_alert": int(bool(final.get("new_alert"))), "report_written": int(bool(final.get("report_written"))),
        "state_json": json.dumps(final, default=str)}])
    final["status"] = status
    return final
