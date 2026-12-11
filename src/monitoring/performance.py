"""Agent performance for the final report (brief §10): alert quality, drift checks, LLM failures
and the live forecast error, all measured from the logs the agents wrote.

Alert quality compares, for every issue hour, the hazards the Alert Agent raised with the hazards
the SAME rules find in what was later observed over those 24 hours:
- a raised hazard that the observations confirm is a hit, otherwise a false alarm;
- an observed hazard that was not raised is a miss.
Hazards are compared by (metric, direction), whatever the level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import alerts as A
from src.agents.forecast import heat_index_c
from src.monitoring.drift import matured_errors

HORIZON = 24


def _observed_table(observed: pd.DataFrame) -> pd.DataFrame:
    t = observed.copy()
    if {"temp_c", "humidity_pct"} <= set(t.columns):
        t["heat_index_c"] = heat_index_c(t["temp_c"], t["humidity_pct"])
    return t


def alert_quality(alerts: pd.DataFrame, observed: pd.DataFrame) -> dict:
    """Hits, false alarms and misses over the issue hours whose 24 h have been fully observed."""
    out = {"issue_hours": 0, "hits": 0, "false_alarms": 0, "misses": 0, "by_hazard": {}}
    if alerts.empty or observed.empty:
        return out
    by_id = {r["id"]: r for r in A.rules()}
    obs = _observed_table(observed)
    newest = alerts.sort_values("run_ts").drop_duplicates(["issue_ts", "rule", "audience"], keep="last")
    newest = newest[newest["run_id"].isin(newest.sort_values("run_ts").groupby("issue_ts")["run_id"].last())]
    for issue_ts, g in newest.groupby("issue_ts"):
        start = pd.Timestamp(int(issue_ts), unit="s", tz="UTC")
        window = obs.loc[start + pd.Timedelta(hours=1): start + pd.Timedelta(hours=HORIZON)]
        if len(window) < HORIZON:                   # not fully observed yet
            continue
        out["issue_hours"] += 1
        raised = {(by_id[r]["metric"], by_id[r]["op"]) for r in g["rule"] if r in by_id}
        seen = {(h["metric"], h["op"]) for h in A.evaluate(window)}
        for key in raised | seen:
            name = f"{key[0]} {key[1]}"
            s = out["by_hazard"].setdefault(name, {"hits": 0, "false_alarms": 0, "misses": 0})
            kind = "hits" if key in raised and key in seen else "false_alarms" if key in raised else "misses"
            s[kind] += 1
            out[kind] += 1
    h, fa, m = out["hits"], out["false_alarms"], out["misses"]
    out["precision"] = h / (h + fa) if h + fa else None
    out["recall"] = h / (h + m) if h + m else None
    return out


def llm_stats(calls: pd.DataFrame) -> dict:
    """Per agent: how often each provider answered, and how often only the template was left."""
    if calls.empty:
        return {}
    out = {}
    for agent, g in calls.groupby("agent"):
        runs = g["run_id"].nunique()
        final = g.sort_values(["called_ts", "attempt"]).groupby("run_id").tail(1)
        answered = final[final["status"] == "ok"]["provider"].value_counts().to_dict()
        out[agent] = {"runs": int(runs), "attempts": int(len(g)),
                      "failed_attempts": int((~g["status"].isin(["ok", "fallback"])).sum()),
                      "answered_by": {k: int(v) for k, v in answered.items()},
                      "template_used": int((final["provider"] == "template").sum()),
                      "median_latency_ms_ok": float(g.loc[g["status"] == "ok", "latency_ms"].median())
                      if (g["status"] == "ok").any() else None,
                      "errors": {k: int(v) for k, v in g.loc[g["status"] != "ok", "status"].value_counts().items()}}
    return out


def drift_stats(drift: pd.DataFrame) -> dict:
    if drift.empty:
        return {}
    out = {}
    for kind, g in drift.groupby("drift_type"):
        scored = g[g["score"].notna()]
        out[kind] = {"checks": int(len(g)), "scored": int(len(scored)), "drifted": int(g["drifted"].sum()),
                     "max_score": float(scored["score"].max()) if len(scored) else None,
                     "threshold": float(g["threshold"].iloc[0]),
                     "actions": sorted(set(g.loc[g["drifted"] == 1, "action_taken"]))}
    return out


def run_stats(states: pd.DataFrame) -> dict:
    if states.empty:
        return {}
    return {"runs": int(len(states)),
            "by_status": {k: int(v) for k, v in states["status"].value_counts().items()},
            "by_type": {k: int(v) for k, v in states["run_type"].value_counts().items()},
            "reports_written": int((states["report_written"] == 1).sum()),
            "new_alerts": int((states["new_alert"] == 1).sum()),
            "first": int(states["run_ts"].min()), "last": int(states["run_ts"].max())}


def live_error(forecasts: pd.DataFrame, observed: pd.DataFrame) -> dict:
    """MAE of the +24 h forecasts against what was observed (wind direction: circular, calm skipped)."""
    if forecasts.empty or observed.empty:
        return {}
    e = matured_errors(forecasts, observed)
    out = {}
    for metric, g in e.groupby("metric"):
        if metric == "wind_dir":
            g = g[g["speed"] >= 1.0]
        if len(g):
            out[metric] = {"n": int(len(g)), "mae": float(np.mean(g["error"]))}
    return out


def summarize(logs: dict) -> dict:
    obs = logs.get("observed", pd.DataFrame())
    return {"runs": run_stats(logs["agent_state"]),
            "alert_quality": alert_quality(logs["alerts"], obs),
            "llm": llm_stats(logs["agent_call_log"]),
            "drift": drift_stats(logs["drift_log"]),
            "live_error_h24": live_error(logs["forecasts"], obs)}


def markdown(s: dict) -> str:
    """The summary as Markdown tables for the report."""
    lines = ["# Agent performance", ""]
    r = s.get("runs") or {}
    if r:
        first, last = (pd.Timestamp(r[k], unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M") for k in ("first", "last"))
        lines += [f"Agent runs from {first} to {last} UTC: **{r['runs']}** "
                  f"({', '.join(f'{k} {v}' for k, v in r['by_status'].items())}); "
                  f"{r['reports_written']} reports, {r['new_alerts']} runs with a new alert.", ""]
    q = s.get("alert_quality") or {}
    if q.get("issue_hours"):
        pct = (lambda v: "–" if v is None else f"{100 * v:.0f}%")
        lines += ["## Alert quality", "",
                  f"{q['issue_hours']} fully observed issue hours: precision {pct(q['precision'])}, "
                  f"recall {pct(q['recall'])}.", "", "| Hazard | Hits | False alarms | Misses |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['hits']} | {v['false_alarms']} | {v['misses']} |" for k, v in sorted(q["by_hazard"].items())]
        lines.append("")
    if s.get("llm"):
        lines += ["## Language model calls", "",
                  "| Agent | Runs | Attempts | Failed attempts | Answered by | Template used | Median latency (ms) |",
                  "|---|---|---|---|---|---|---|"]
        for agent, v in s["llm"].items():
            by = ", ".join(f"{k} {n}" for k, n in v["answered_by"].items()) or "–"
            lat = "–" if v["median_latency_ms_ok"] is None else f"{v['median_latency_ms_ok']:.0f}"
            lines.append(f"| {agent} | {v['runs']} | {v['attempts']} | {v['failed_attempts']} | {by} | "
                         f"{v['template_used']} | {lat} |")
        lines.append("")
    if s.get("drift"):
        lines += ["## Drift checks", "", "| Type | Checks | With a score | Drifted | Highest score | Threshold |",
                  "|---|---|---|---|---|---|"]
        for kind, v in s["drift"].items():
            mx = "–" if v["max_score"] is None else f"{v['max_score']:.2f}"
            lines.append(f"| {kind} | {v['checks']} | {v['scored']} | {v['drifted']} | {mx} | {v['threshold']} |")
        lines.append("")
    if s.get("live_error_h24"):
        lines += ["## Live forecast error (+24 h)", "", "| Metric | Forecasts checked | MAE |", "|---|---|---|"]
        lines += [f"| {m} | {v['n']} | {v['mae']:.3f} |" for m, v in s["live_error_h24"].items()]
        lines.append("")
    return "\n".join(lines)
