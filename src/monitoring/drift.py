"""Drift detection (brief §6, Drift Agent): data drift and model drift, checked every run.

Data drift: are the live inputs unusual?
    Live window: the last 7 days of hourly features. Reference: the SAME time of year in the
    training years (day of year within ±15 days of the live window, every training year).
    Weather is seasonal, so comparing a December week with the whole year would flag drift
    every winter. Score per key feature: how far the live 7-day mean is from the seasonal
    mean, in units of the usual week-to-week spread of 7-day means in the reference
    (|z|). The metric's score is the median |z| of its key features. Threshold 2.5:
    calibrated on the 66 weeks after the training period, it would have fired in 0-2 % of
    weeks (docs/drift.md). A plain PSI was tried first and fired in 30-80 % of weeks, because
    one week of weather is always narrower than a whole season; it is still logged as detail.

Model drift: are the forecasts getting worse?
    Every forecast made 24 h before an hour that has now been observed is compared with the
    observation. Score: rolling 7-day MAE / the model's validation MAE at + 24 h (Model
    Registry). Threshold 1.5, and at least 72 matured forecasts are needed before judging.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LIVE_DAYS = 7
SEASON_DAYS = 15
Z_THRESHOLD = 2.5
MAE_RATIO_THRESHOLD = 1.5
MIN_MATURED = 72
MODEL_DRIFT_DAYS = 7
CALM_MS = 1.0          # wind direction is not scored below this speed (as in training)

KEY_FEATURES = {
    "aqi_us": ["aqi_us", "pm2_5", "pm10", "temp_c", "humidity_pct", "wind_speed_ms"],
    "temp_c": ["temp_c", "dew_point_c", "cloud_cover_pct", "pressure_hpa"],
    "precip_mm": ["humidity_pct", "dew_point_c", "cloud_cover_pct", "pressure_hpa"],
    "rain_occurred": ["humidity_pct", "dew_point_c", "cloud_cover_pct", "pressure_hpa"],
    "humidity_pct": ["humidity_pct", "temp_c", "dew_point_c"],
    "uv_index": ["uv_index", "cloud_cover_pct"],
    "wind_speed_ms": ["wind_speed_ms", "wind_gust_ms", "pressure_hpa"],
    "wind_dir": ["wind_dir_sin", "wind_dir_cos", "wind_speed_ms"],
}


def psi(reference: pd.Series, live: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with bins at the reference quantiles. Ties (for example UV = 0
    at night) merge bins, so each distinct edge is used once."""
    ref, liv = reference.dropna().to_numpy(float), live.dropna().to_numpy(float)
    if len(ref) < 50 or len(liv) < 24:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
    lv = np.bincount(np.searchsorted(edges, liv, side="right"), minlength=len(edges) + 1) / len(liv)
    r, lv = np.maximum(r, eps), np.maximum(lv, eps)
    return float(np.sum((lv - r) * np.log(lv / r)))


def weekly_means(series: pd.Series, hours: int = LIVE_DAYS * 24) -> pd.Series:
    """7-day means inside each contiguous block of the reference (one block per training
    year), sampled once a day, so no window bridges two years."""
    s = series.dropna()
    if s.empty:
        return s
    block = (s.index.to_series().diff() > pd.Timedelta(days=2)).cumsum()
    parts = [g.rolling(hours, min_periods=int(hours * 0.7)).mean().iloc[::24] for _, g in s.groupby(block)]
    return pd.concat(parts).dropna()


def zscore(reference: pd.Series, live: pd.Series) -> float:
    wm = weekly_means(reference)
    lv = live.dropna()
    if len(wm) < 5 or len(lv) < 24 or not wm.std() > 0:
        return float("nan")
    return float(abs(lv.mean() - wm.mean()) / wm.std())


def seasonal_reference(frame: pd.DataFrame, live_end: pd.Timestamp, train_end: pd.Timestamp,
                       live_days: int = LIVE_DAYS, season_days: int = SEASON_DAYS) -> pd.DataFrame:
    """Training-period hours whose day of year is near the live window's."""
    mid = live_end - pd.Timedelta(days=live_days / 2)
    hist = frame.loc[:train_end]
    doy = hist.index.dayofyear.to_numpy()
    d = np.abs(doy - mid.dayofyear)
    d = np.minimum(d, 365 - d)                       # wrap around new year
    return hist[d <= season_days + live_days / 2]


def reference_windows(live_end: pd.Timestamp, train_start: pd.Timestamp, train_end: pd.Timestamp,
                      live_days: int = LIVE_DAYS, season_days: int = SEASON_DAYS) -> list[tuple]:
    """(start, end) of the same season in every training year: only these hours are read."""
    mid = live_end - pd.Timedelta(days=live_days / 2)
    half = pd.Timedelta(days=season_days + live_days / 2)
    out = []
    for back in range(1, 12):
        c = mid - pd.DateOffset(years=back)
        a, b = max(c - half, train_start), min(c + half, train_end)
        if a < b:
            out.append((a, b))
        if c + half < train_start:
            break
    return out


def data_drift(live: pd.DataFrame, reference: pd.DataFrame, metrics=KEY_FEATURES) -> list[dict]:
    out = []
    for metric, cols in metrics.items():
        cols = [c for c in cols if c in live and c in reference]
        z = {c: zscore(reference[c], live[c]) for c in cols}
        valid = [v for v in z.values() if np.isfinite(v)]
        score = float(np.median(valid)) if valid else float("nan")
        out.append({"metric": metric, "drift_type": "data", "score": score, "threshold": Z_THRESHOLD,
                    "drifted": int(np.isfinite(score) and score > Z_THRESHOLD), "n": int(live.shape[0]),
                    "detail": {"z": {k: round(v, 2) for k, v in z.items() if np.isfinite(v)},
                               "psi": {c: round(psi(reference[c], live[c]), 2) for c in cols}}})
    return out


def matured_errors(forecasts: pd.DataFrame, observed: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """Join +24 h forecasts with what was observed at their target hour: metric, target, error."""
    if forecasts.empty:
        return pd.DataFrame(columns=["metric", "target_ts", "error", "speed"])
    f = forecasts[forecasts["horizon_h"] == horizon].copy()
    f = f.sort_values("written_ts" if "written_ts" in f else "issue_ts").drop_duplicates(["metric", "target_ts"], keep="last")
    obs = observed.copy()
    obs["wind_dir"] = np.degrees(np.arctan2(obs["wind_dir_sin"], obs["wind_dir_cos"])) % 360 \
        if {"wind_dir_sin", "wind_dir_cos"} <= set(obs) else np.nan
    # seconds since 1970, whatever the time unit of the index (pandas 3 uses seconds, pandas 2 nanoseconds)
    obs["target_ts"] = ((obs.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
    rows = []
    for metric, g in f.groupby("metric"):
        if metric not in obs:
            continue
        cols = list(dict.fromkeys(["target_ts", metric, "wind_speed_ms"]))
        m = g.merge(obs[cols].rename(columns={metric: "observed"}), on="target_ts", how="inner")
        m = m.dropna(subset=["observed"])
        speed = m["observed"] if metric == "wind_speed_ms" else m["wind_speed_ms"]
        if metric == "wind_dir":
            d = np.abs(m["value"] - m["observed"]) % 360
            err = np.minimum(d, 360 - d)
        else:
            err = (m["value"] - m["observed"]).abs()
        rows.append(pd.DataFrame({"metric": metric, "target_ts": m["target_ts"].to_numpy(),
                                  "error": np.asarray(err, float), "speed": speed.to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["metric", "target_ts", "error", "speed"])


def model_drift(errors: pd.DataFrame, validation_mae: dict[str, float], now_ts: int,
                days: int = MODEL_DRIFT_DAYS) -> list[dict]:
    out = []
    recent = errors[errors["target_ts"] > now_ts - days * 86400] if not errors.empty else errors
    for metric, base in validation_mae.items():
        e = recent[recent["metric"] == metric] if not recent.empty else recent
        if metric == "wind_dir" and not e.empty:
            e = e[e["speed"] >= CALM_MS]
        n = int(len(e))
        mae = float(e["error"].mean()) if n else float("nan")
        ok = n >= MIN_MATURED and base and np.isfinite(base) and base > 0
        score = mae / base if ok else float("nan")
        out.append({"metric": metric, "drift_type": "model", "score": score, "threshold": MAE_RATIO_THRESHOLD,
                    "drifted": int(ok and score > MAE_RATIO_THRESHOLD), "n": n,
                    "detail": {"recent_mae": round(mae, 4) if n else None, "validation_mae": base,
                               "status": "ok" if ok else f"waiting for {MIN_MATURED} matured forecasts"}})
    return out


def validation_mae(meta: dict) -> float:
    s = meta.get("validation_scores_h24", {})
    if meta.get("metric") == "wind_dir":
        return float(s.get("circular_mae_deg", s.get("mae", float("nan"))))
    return float(s.get("mae", float("nan")))
