"""Agent performance measures: alert hits / false alarms / misses and LLM stats."""

import numpy as np
import pandas as pd

from src.monitoring import performance as P

T0 = 1_796_860_800


def observed(aqi):
    idx = pd.date_range(pd.Timestamp(T0, unit="s", tz="UTC"), periods=len(aqi), freq="h")
    return pd.DataFrame({"aqi_us": aqi, "temp_c": 15.0, "humidity_pct": 50.0, "uv_index": 1.0,
                         "wind_speed_ms": 2.0, "precip_mm": 0.0, "rain_occurred": 0.0}, index=idx)


def alert_row(issue_ts, rule, run_ts=None):
    return {"run_id": f"r{issue_ts}", "run_ts": run_ts or issue_ts + 600, "issue_ts": issue_ts,
            "rule": rule, "audience": "general_public"}


def test_hits_false_alarms_and_misses():
    aqi = np.full(60, 80.0)
    aqi[5:10] = 180.0                         # unhealthy hours, observed within issue hour T0's next 24 h
    obs = observed(aqi)
    alerts = pd.DataFrame([
        alert_row(T0, "aqi_unhealthy"),                   # hit (any AQI level counts)
        alert_row(T0, "strong_wind"),                     # false alarm
        alert_row(T0 + 24 * 3600, "none"),                # nothing raised, nothing seen
        alert_row(T0 + 40 * 3600, "none"),                # window not fully observed: skipped
    ])
    q = P.alert_quality(alerts, obs)
    assert q["issue_hours"] == 2
    assert (q["hits"], q["false_alarms"], q["misses"]) == (1, 1, 0)
    assert q["precision"] == 0.5 and q["recall"] == 1.0

    missed = P.alert_quality(pd.DataFrame([alert_row(T0, "none")]), obs)
    assert missed["misses"] == 1 and missed["recall"] == 0.0


def test_llm_stats_counts_fallbacks():
    calls = pd.DataFrame([
        {"run_id": "a", "agent": "alert", "provider": "openai", "status": "ok", "attempt": 1, "called_ts": 1,
         "latency_ms": 500.0},
        {"run_id": "b", "agent": "alert", "provider": "openai", "status": "timeout", "attempt": 1, "called_ts": 2,
         "latency_ms": 30000.0},
        {"run_id": "b", "agent": "alert", "provider": "groq", "status": "error", "attempt": 1, "called_ts": 3,
         "latency_ms": 100.0},
        {"run_id": "b", "agent": "alert", "provider": "template", "status": "fallback", "attempt": 1,
         "called_ts": 4, "latency_ms": 0.0},
    ])
    s = P.llm_stats(calls)["alert"]
    assert s["runs"] == 2 and s["failed_attempts"] == 2 and s["template_used"] == 1
    assert s["answered_by"] == {"openai": 1} and s["median_latency_ms_ok"] == 500.0


def test_summary_of_empty_logs_is_empty_but_valid():
    empty = pd.DataFrame()
    s = P.summarize({k: empty for k in ("agent_state", "alerts", "agent_call_log", "drift_log", "forecasts")})
    assert P.markdown(s).startswith("# Agent performance")
