"""Scores. The brief asks for RMSE, MAE and R² for every metric; extra scores where those alone
mislead (rain probability, wind direction)."""

from __future__ import annotations

import numpy as np


def _clean(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    return y[ok], p[ok]


def regression(y, p) -> dict:
    y, p = _clean(y, p)
    if y.size == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    err = p - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"n": int(y.size), "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan}


def probability(y, p) -> dict:
    """Rain probability: Brier score (= MSE of the probability), so RMSE = sqrt(Brier)."""
    out = regression(y, p)
    y, p = _clean(y, p)
    out["brier"] = float(((p - y) ** 2).mean()) if y.size else np.nan
    out["pr_auc"] = pr_auc(y, p)
    return out


def pr_auc(y, p) -> float:
    """Average precision (area under the precision-recall curve)."""
    from sklearn.metrics import average_precision_score

    y, p = _clean(y, p)
    return float(average_precision_score(y, p)) if 0 < y.sum() < y.size else np.nan


def angle_error(deg_true, deg_pred) -> np.ndarray:
    """Smallest angle between two directions, 0 - 180 degrees."""
    d = np.abs(np.asarray(deg_pred, float) - np.asarray(deg_true, float)) % 360
    return np.minimum(d, 360 - d)


def direction(sin_t, cos_t, sin_p, cos_p, speed_true=None, calm: float = 1.0) -> dict:
    """Wind direction from predicted sine and cosine; calm hours (< 1 m/s) are left out."""
    true = np.degrees(np.arctan2(sin_t, cos_t)) % 360
    pred = np.degrees(np.arctan2(sin_p, cos_p)) % 360
    ok = np.isfinite(true) & np.isfinite(pred)
    if speed_true is not None:
        ok &= np.asarray(speed_true, float) >= calm
    e = angle_error(true[ok], pred[ok])
    vec = np.sqrt((np.asarray(sin_p)[ok] - np.asarray(sin_t)[ok]) ** 2 + (np.asarray(cos_p)[ok] - np.asarray(cos_t)[ok]) ** 2)
    return {"n": int(ok.sum()), "circular_mae_deg": float(e.mean()) if e.size else np.nan,
            "vector_rmse": float(np.sqrt((vec ** 2).mean())) if vec.size else np.nan}


# The score each metric is judged and promoted on (lower is better).
PRIMARY = {"aqi_us": "rmse", "temp_c": "rmse", "precip_mm": "rmse", "humidity_pct": "rmse",
           "uv_index": "rmse", "wind_speed_ms": "rmse", "rain_occurred": "brier",
           "wind_dir": "circular_mae_deg"}
