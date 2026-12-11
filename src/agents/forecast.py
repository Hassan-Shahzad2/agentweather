"""Forecast Agent: newest features + current production model of every metric (Model Registry)
-> forecast for each of the next 24 hours -> Forecast Ledger rows.

The newest stored hour is the issue hour t. Models see the same inputs as in training: the
recent hourly feature table (the LSTM needs 72 h of history, SARIMAX a warm-up of about 30
days), so the agent loads the last 40 days. Missing hours are filled forward (at most 6 h)
before forecasting; a model that cannot produce a value leaves that hour out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training import data as D
from src.training import evaluate as E

HISTORY_DAYS = 40
METRICS = list(E.METRIC_TARGETS)       # aqi_us, temp_c, precip_mm, rain_occurred, humidity_pct, uv_index, wind_speed_ms, wind_dir
UNITS = {"aqi_us": "US AQI", "temp_c": "°C", "precip_mm": "mm", "rain_occurred": "probability",
         "humidity_pct": "%", "uv_index": "UV index", "wind_speed_ms": "m/s", "wind_dir": "degrees"}
LABELS = {"aqi_us": "Air quality (US AQI)", "temp_c": "Temperature", "precip_mm": "Precipitation",
          "rain_occurred": "Chance of rain", "humidity_pct": "Humidity", "uv_index": "UV index",
          "wind_speed_ms": "Wind speed", "wind_dir": "Wind direction"}


def hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Complete hourly index (UTC); short gaps are filled forward."""
    frame = frame.sort_index()
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    return frame.reindex(full).ffill(limit=6)


def live_dataset(frame: pd.DataFrame, features: list[str]) -> D.Dataset:
    """A Dataset with only the feature table: enough for every model's predict()."""
    empty = pd.Series("none", index=frame.index)
    return D.Dataset(frame, list(features), {}, {}, empty)


def night_series(meta: dict) -> pd.Series | None:
    table = meta.get("night_table")
    if not table:
        return None
    keys = [tuple(int(x) for x in k.split("_")) for k in table]
    return pd.Series(list(table.values()), index=pd.MultiIndex.from_tuples(keys), dtype=bool)


def forecast_metric(art, frame: pd.DataFrame, issue: pd.Timestamp) -> np.ndarray:
    """24 values (t + 1 ... t + 24) for one registered metric artifact."""
    ds = live_dataset(frame, art.meta.get("features", []))
    night = night_series(art.meta)
    rows = pd.DatetimeIndex([issue])
    preds = {t: E.predict(m, ds, t, rows, night)[0] for t, m in art.models.items()}
    if art.metric == "wind_dir":
        return np.degrees(np.arctan2(preds["wind_dir_sin"], preds["wind_dir_cos"])) % 360
    return preds[E.METRIC_TARGETS[art.metric][0]]


def run(frame: pd.DataFrame, registry, run_id: str, log=print, artifacts: dict | None = None) -> tuple[list[dict], dict, list[str]]:
    """Returns (ledger rows, model versions, errors). frame: recent hourly features, UTC index."""
    frame = hourly(frame)
    issue = frame.index.max()
    rows, versions, errors = [], {}, []
    for metric in METRICS:
        try:
            v = registry.production_version(metric)
            if v is None:
                errors.append(f"{metric}: no production model in the registry")
                continue
            art = registry.load(metric, v)
            if artifacts is not None:
                artifacts[metric] = art
            values = forecast_metric(art, frame, issue)
        except Exception as e:  # noqa: BLE001 - one metric failing must not stop the others
            errors.append(f"{metric}: {type(e).__name__}: {e}"[:300])
            continue
        versions[metric] = int(v)
        for h, value in zip(D.HORIZONS, values):
            if value is None or not np.isfinite(value):
                continue
            rows.append({"run_id": run_id, "issue_ts": int(issue.timestamp()),
                         "target_ts": int((issue + pd.Timedelta(hours=h)).timestamp()), "horizon_h": h,
                         "metric": metric, "value": round(float(value), 4), "unit": UNITS[metric],
                         "model_name": f"aw_{metric}", "model_version": int(v), "model_family": art.family})
        log(f"  {metric:<14} {art.family:<8} v{v}: next 24 h {np.nanmin(values):.3g} .. {np.nanmax(values):.3g}")
    return rows, versions, errors


def as_table(rows: list[dict]) -> pd.DataFrame:
    """Ledger rows -> one row per target hour, one column per metric."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    t = df.pivot_table(index="target_ts", columns="metric", values="value")
    t.index = pd.to_datetime(t.index, unit="s", utc=True)
    if {"temp_c", "humidity_pct"} <= set(t.columns):
        t["heat_index_c"] = heat_index_c(t["temp_c"], t["humidity_pct"])
    return t


HEAT_INDEX_MAX_C = 60.0


def heat_index_c(temp_c, rh) -> pd.Series:
    """NOAA heat index (Rothfusz regression with the NWS adjustments), in °C. Below about
    27 °C the simple formula is used, as in the NWS method. The formula is only fitted up to
    the edge of the NOAA chart, so values are capped at 60 °C ("extreme danger" anyway)."""
    T = np.asarray(temp_c, float) * 9 / 5 + 32
    R = np.asarray(rh, float)
    simple = 0.5 * (T + 61.0 + (T - 68.0) * 1.2 + R * 0.094)
    full = (-42.379 + 2.04901523 * T + 10.14333127 * R - 0.22475541 * T * R - 6.83783e-3 * T ** 2
            - 5.481717e-2 * R ** 2 + 1.22874e-3 * T ** 2 * R + 8.5282e-4 * T * R ** 2 - 1.99e-6 * T ** 2 * R ** 2)
    adj = np.where((R < 13) & (T >= 80) & (T <= 112), -((13 - R) / 4) * np.sqrt(np.maximum(0, 17 - np.abs(T - 95)) / 17), 0)
    adj = np.where((R > 85) & (T >= 80) & (T <= 87), ((R - 85) / 10) * ((87 - T) / 5), adj)
    hi = np.where((simple + T) / 2 >= 80, full + adj, simple)
    out = np.minimum((hi - 32) * 5 / 9, HEAT_INDEX_MAX_C)   # the NOAA chart ends here
    return pd.Series(out, index=getattr(temp_c, "index", None))
