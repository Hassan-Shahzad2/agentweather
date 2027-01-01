"""Pure functions that turn the agent logs into what the dashboard shows.

Kept free of Streamlit so they can be tested. Every function accepts an empty
DataFrame and then returns an empty result, so the dashboard shows a friendly
"nothing yet" message instead of crashing.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.agents.forecast import LABELS, UNITS
from src.monitoring.drift import matured_errors

TZ = "Asia/Karachi"                       # Lahore local time (UTC+5, no daylight saving)
METRIC_ORDER = ["aqi_us", "temp_c", "precip_mm", "rain_occurred", "humidity_pct", "uv_index",
                "wind_speed_ms", "wind_dir"]
LEVEL_ORDER = {"severe": 0, "warning": 1, "advisory": 2, "none": 3}
AUDIENCE_LABELS = {"general_public": "General public", "sensitive_groups": "Sensitive groups",
                   "outdoor_workers": "Outdoor workers"}


def local_time(ts) -> pd.Series | pd.Timestamp:
    """Unix seconds (number or Series) -> Lahore local time."""
    return pd.to_datetime(ts, unit="s", utc=True).tz_convert(TZ) if not isinstance(ts, pd.Series) \
        else pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(TZ)


def latest_forecast(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Forecast of the newest issue hour: metric, horizon_h, target time, value, unit, model."""
    if forecasts.empty:
        return forecasts
    f = forecasts[forecasts["issue_ts"] == forecasts["issue_ts"].max()]
    if "written_ts" in f:                           # re-runs of the same hour: keep the newest
        f = f.sort_values("written_ts")
    f = f.drop_duplicates(["metric", "horizon_h"], keep="last").copy()
    f["time"] = local_time(f["target_ts"])
    f["label"] = f["metric"].map(LABELS)
    return f.sort_values(["metric", "horizon_h"]).reset_index(drop=True)


def wind_dir_name(deg: float) -> str:
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def observed_series(observed: pd.DataFrame, metric: str) -> pd.Series | None:
    """Observed values of a forecast metric. Wind direction is stored as degrees (wind_dir_deg)
    or as its sine and cosine in the feature table, not under the forecast name wind_dir."""
    if observed.empty:
        return None
    if metric in observed:
        return observed[metric].dropna()
    if metric == "wind_dir":
        if "wind_dir_deg" in observed:
            return observed["wind_dir_deg"].dropna()
        if {"wind_dir_sin", "wind_dir_cos"} <= set(observed.columns):
            sc = observed[["wind_dir_sin", "wind_dir_cos"]].dropna()
            return pd.Series(np.degrees(np.arctan2(sc["wind_dir_sin"], sc["wind_dir_cos"])) % 360, index=sc.index)
    return None


BOUNDS = {"aqi_us": (0, 500), "temp_c": (None, None), "precip_mm": (0, None), "humidity_pct": (0, 100),
          "uv_index": (0, None), "wind_speed_ms": (0, None)}


def with_ranges(latest: pd.DataFrame, models: dict | None) -> pd.DataFrame:
    """Add `lower` and `upper` (the 80 % range) to every forecast row, from each production
    model's out-of-sample errors per horizon (model_meta.json, written by the daily training).
    Rain probability has no range (it is already a probability); wind direction gets a
    +/- spread in degrees."""
    out = latest.copy()
    out["lower"], out["upper"] = np.nan, np.nan
    if out.empty or not models:
        return out
    for metric, g in out.groupby("metric"):
        iv = (models.get(metric) or {}).get("interval")
        if not iv:
            continue
        j = g["horizon_h"].astype(int).clip(1, len(iv["lower"])) - 1
        lo = g["value"].to_numpy() + np.asarray(iv["lower"])[j]
        hi = g["value"].to_numpy() + np.asarray(iv["upper"])[j]
        if metric == "wind_dir":
            lo, hi = lo % 360, hi % 360
        else:
            a, b = BOUNDS.get(metric, (None, None))
            lo, hi = np.clip(lo, a, b), np.clip(hi, a, b)
        out.loc[g.index, "lower"], out.loc[g.index, "upper"] = lo, hi
    return out


def metric_cards(latest: pd.DataFrame, observed: pd.DataFrame) -> list[dict]:
    """One card per metric: latest observation, +24 h forecast and the 24 h range."""
    cards = []
    if latest.empty:
        return cards
    for metric in METRIC_ORDER:
        g = latest[latest["metric"] == metric]
        if g.empty:
            continue
        s = observed_series(observed, metric)
        now = float(s.iloc[-1]) if s is not None and len(s) else None
        h24 = g[g["horizon_h"] == g["horizon_h"].max()]["value"].iloc[0]
        last = g[g["horizon_h"] == g["horizon_h"].max()]
        lower = float(last["lower"].iloc[0]) if "lower" in last and last["lower"].notna().any() else None
        upper = float(last["upper"].iloc[0]) if "upper" in last and last["upper"].notna().any() else None
        cards.append({"metric": metric, "label": LABELS[metric], "unit": UNITS[metric], "now": now,
                      "in_24h": float(h24), "low": float(g["value"].min()), "high": float(g["value"].max()),
                      "lower_24h": lower, "upper_24h": upper,
                      "model": f"{g['model_family'].iloc[0]} v{int(g['model_version'].iloc[0])}"})
    return cards


def history_and_forecast(latest: pd.DataFrame, observed: pd.DataFrame, metric: str,
                         hours_back: int = 48) -> pd.DataFrame:
    """Long table for a chart: observed history and the forecast, with a 'kind' column."""
    parts = []
    o = observed_series(observed, metric)
    if o is not None and len(o):
        o = o.iloc[-hours_back:]
        idx = o.index.tz_convert(TZ) if o.index.tz is not None else o.index.tz_localize("UTC").tz_convert(TZ)
        parts.append(pd.DataFrame({"time": idx, "value": o.to_numpy(), "kind": "observed"}))
    f = latest[latest["metric"] == metric] if not latest.empty else latest
    if not f.empty:
        part = pd.DataFrame({"time": f["time"].to_numpy(), "value": f["value"].to_numpy(), "kind": "forecast"})
        if "lower" in f and metric != "wind_dir":
            part["lower"], part["upper"] = f["lower"].to_numpy(), f["upper"].to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["time", "value", "kind"])


def latest_run(table: pd.DataFrame, time_col: str = "run_ts") -> pd.DataFrame:
    if table.empty:
        return table
    return table[table["run_id"] == table.sort_values(time_col)["run_id"].iloc[-1]]


def active_alerts(alerts: pd.DataFrame) -> pd.DataFrame:
    """Alerts of the newest Alert Agent run, worst level first ('none' rows removed)."""
    a = latest_run(alerts)
    if a.empty:
        return a
    a = a[a["rule"] != "none"].copy()
    a["rank"] = a["level"].map(LEVEL_ORDER).fillna(9)
    a["peak_time"] = local_time(a["peak_ts"])
    return a.sort_values(["rank", "rule", "audience"]).drop(columns="rank").reset_index(drop=True)


def alert_history(alerts: pd.DataFrame) -> pd.DataFrame:
    """One row per alert raised (any audience), newest first."""
    if alerts.empty:
        return alerts
    a = alerts[alerts["rule"] != "none"].drop_duplicates(["run_id", "rule"]).copy()
    a["time"] = local_time(a["run_ts"])
    a["peak_time"] = local_time(a["peak_ts"])
    cols = ["time", "level", "hazard", "value", "threshold", "peak_time", "is_new", "source", "llm_model"]
    return a.sort_values("run_ts", ascending=False)[cols].reset_index(drop=True)


def latest_report(reports: pd.DataFrame) -> dict | None:
    if reports.empty:
        return None
    return reports.sort_values("run_ts").iloc[-1].to_dict()


def run_timeline(states: pd.DataFrame) -> pd.DataFrame:
    """Agent runs, newest first, with readable columns."""
    if states.empty:
        return states
    s = states.sort_values("run_ts", ascending=False).copy()
    s["time"] = local_time(s["run_ts"])
    return s[["time", "run_type", "status", "new_alert", "report_written", "model_versions", "run_id"]] \
        .reset_index(drop=True)


def llm_summary(calls: pd.DataFrame) -> pd.DataFrame:
    """Calls per agent, provider and status, with the median latency."""
    if calls.empty:
        return calls
    return (calls.groupby(["agent", "provider", "model", "status"], dropna=False)
            .agg(calls=("call_id", "count"), median_latency_ms=("latency_ms", "median"))
            .reset_index().sort_values(["agent", "provider", "status"]))


def failed_calls(calls: pd.DataFrame) -> pd.DataFrame:
    """The failure log: every LLM attempt that did not succeed (newest first)."""
    if calls.empty:
        return calls
    f = calls[calls["status"] != "ok"].copy()
    f["time"] = local_time(f["called_ts"])
    return f.sort_values("called_ts", ascending=False)[
        ["time", "agent", "provider", "model", "attempt", "status", "error"]].reset_index(drop=True)


def drift_latest(drift: pd.DataFrame) -> pd.DataFrame:
    """Newest check per metric and drift type, with the score as a share of its threshold."""
    if drift.empty:
        return drift
    d = drift.sort_values("run_ts").drop_duplicates(["metric", "drift_type"], keep="last").copy()
    d["label"] = d["metric"].map(LABELS).fillna(d["metric"])
    d["share_of_threshold"] = d["score"] / d["threshold"]
    d["time"] = local_time(d["run_ts"])
    return d.sort_values(["drift_type", "metric"]).reset_index(drop=True)


def drift_events(drift: pd.DataFrame) -> pd.DataFrame:
    if drift.empty:
        return drift
    d = drift[drift["drifted"] == 1].copy()
    d["time"] = local_time(d["run_ts"])
    return d.sort_values("run_ts", ascending=False)[
        ["time", "metric", "drift_type", "score", "threshold", "action_taken"]].reset_index(drop=True)


def drift_detail(row: dict) -> dict:
    try:
        return json.loads(row.get("detail") or "{}")
    except (TypeError, ValueError):
        return {}


def forecast_errors(forecasts: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """+24 h forecasts whose target hour has been observed: metric, time, absolute error."""
    if forecasts.empty or observed.empty:
        return pd.DataFrame(columns=["metric", "time", "error"])
    e = matured_errors(forecasts, observed)
    if e.empty:
        return pd.DataFrame(columns=["metric", "time", "error"])
    e["time"] = local_time(e["target_ts"])
    e["label"] = e["metric"].map(LABELS)
    return e


FAMILY_NAMES = {"naive": "Naive", "climatology": "Climatology", "sarimax": "SARIMAX", "ridge": "Ridge",
                "gbm": "Gradient boosting", "lstm": "LSTM"}


def live_models(models: dict) -> pd.DataFrame:
    """One row per metric: the production model and its out-of-sample scores at + 24 h
    (model_meta.json from the daily training)."""
    rows = []
    for metric in METRIC_ORDER:
        m = models.get(metric) if models else None
        if not m:
            continue
        s = m.get("validation_scores_h24") or {}
        primary = m.get("primary_score") or "rmse"
        main = s.get(primary, s.get("rmse"))
        naive = m.get("naive_score_h24")
        refit = (m.get("refit_window") or m.get("train_window") or [None, None])[1]
        rows.append({"Metric": LABELS.get(metric, metric), "Model": FAMILY_NAMES.get(m.get("family"), m.get("family")),
                     "Version": m.get("version"), "RMSE": main, "MAE": s.get("mae"), "R²": s.get("r2"),
                     "Naive RMSE": naive,
                     "Better than naive (%)": 100 * (1 - main / naive) if main and naive else None,
                     "Fitted on data up to": str(refit)[:10] if refit else "",
                     "Trained": str(m.get("trained_at") or "")[:16].replace("T", " ")})
    return pd.DataFrame(rows)


def shap_targets(models: dict) -> dict[str, str]:
    """target -> label for the production models that have SHAP charts (not SARIMAX)."""
    out = {}
    for metric in METRIC_ORDER:
        m = models.get(metric) if models else None
        if not m or m.get("family") not in ("ridge", "gbm", "lstm"):
            continue
        fam = FAMILY_NAMES.get(m["family"], m["family"])
        if metric == "wind_dir":
            out["wind_dir_sin"] = f"Wind direction, sine part ({fam})"
            out["wind_dir_cos"] = f"Wind direction, cosine part ({fam})"
        else:
            out[metric] = f"{LABELS.get(metric, metric)} ({fam})"
    return out


def family_comparison(results: pd.DataFrame, split: str = "validation") -> pd.DataFrame:
    """Fixed-split study: one row per metric, one 'RMSE / MAE / R²' cell per family."""
    r = results[results["split"] == split]
    fams = [f for f in FAMILY_NAMES if f in set(r["family"])]
    rows = []
    for metric in METRIC_ORDER:
        g = r[r["metric"] == metric].set_index("family")
        if g.empty:
            continue
        row = {"Metric": LABELS.get(metric, metric)}
        for f in fams:
            if f not in g.index:
                row[FAMILY_NAMES[f]] = "–"
                continue
            x = g.loc[f]
            if metric == "rain_occurred":
                row[FAMILY_NAMES[f]] = f"Brier {x['brier']:.3f}"
            elif metric == "wind_dir":
                row[FAMILY_NAMES[f]] = f"{x['circular_mae_deg']:.1f}°"
            else:
                row[FAMILY_NAMES[f]] = f"{x['rmse']:.2f} / {x['mae']:.2f} / {x['r2']:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)
