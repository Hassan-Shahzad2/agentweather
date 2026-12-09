"""Training targets (labels): every metric 24 hours after the feature row's hour.

target_m(t) = m(t + 24 h). One feature row at hour t (the "issue time") gets the values that
were observed at t + 24 h (the "target time"). The newest 24 hours have no target yet: they
are forecast-only rows (brief BF-3) and are never used for training.

Shifting only works on a complete hourly index (fusion guarantees one row per hour), so
`shift(-24)` always means "24 hours later", never "24 rows later".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_HOURS = 24

# Metric -> the imputation flag that tells whether its value at the target hour was filled.
LABELS = {
    "aqi_us": "aqi_us_imputed",
    "temp_c": "temp_c_imputed",
    "precip_mm": "precip_mm_imputed",
    "rain_occurred": "precip_mm_imputed",       # derived from precipitation
    "humidity_pct": "humidity_pct_imputed",
    "uv_index": "uv_index_imputed",
    "wind_speed_ms": "wind_speed_ms_imputed",
    "wind_dir_sin": "wind_dir_deg_imputed",    # wind direction as sine and cosine
    "wind_dir_cos": "wind_dir_deg_imputed",
    "wind_dir_deg": "wind_dir_deg_imputed",    # degrees, for reports only
}

TARGET_COLUMNS = [f"target_{m}" for m in LABELS]
FLAG_COLUMNS = sorted({f"target_{flag}" for flag in LABELS.values()}) + ["target_any_imputed"]
COLUMNS = ["target_time"] + TARGET_COLUMNS + FLAG_COLUMNS


def make_targets(df: pd.DataFrame, issue_start=None, issue_end=None) -> pd.DataFrame:
    """Targets for every issue hour t in [issue_start, issue_end] whose t + 24 h is in `df`.

    `df` is the hourly table (complete UTC index) with the metric and *_imputed columns.
    Returns one row per issue hour, indexed by `time` (the issue time).
    """
    idx = df.index
    expected = pd.date_range(idx.min(), idx.max(), freq="h")
    if len(idx) != len(expected) or not (idx == expected).all():
        raise ValueError("make_targets needs a complete hourly index without gaps or duplicates")

    out = pd.DataFrame(index=idx)
    out["target_time"] = idx + pd.Timedelta(hours=HORIZON_HOURS)
    for metric in LABELS:
        out[f"target_{metric}"] = df[metric].astype(float).shift(-HORIZON_HOURS)
    flags = sorted(set(LABELS.values()))
    for flag in flags:
        out[f"target_{flag}"] = df[flag].astype(float).shift(-HORIZON_HOURS)
    has_label = out["target_time"] <= idx.max()           # the newest 24 hours have no label yet
    out = out[has_label].copy()
    for flag in flags:
        out[f"target_{flag}"] = out[f"target_{flag}"].astype(int)
    out["target_any_imputed"] = out[[f"target_{f}" for f in flags]].max(axis=1).astype(int)

    if issue_start is not None:
        out = out[out.index >= issue_start]
    if issue_end is not None:
        out = out[out.index <= issue_end]
    out.index.name = "time"
    return out[COLUMNS]


def check_targets(df: pd.DataFrame, targets: pd.DataFrame, samples: int = 20) -> None:
    """Spot-check that target(t) equals the observation at t + 24 h (raises if not)."""
    if targets.empty:
        return
    rng = np.random.default_rng(0)
    for t in rng.choice(targets.index, size=min(samples, len(targets)), replace=False):
        later = t + pd.Timedelta(hours=HORIZON_HOURS)
        for metric in ("aqi_us", "temp_c", "humidity_pct", "uv_index"):
            a, b = targets.loc[t, f"target_{metric}"], df.loc[later, metric]
            if not np.isclose(a, b, equal_nan=True):
                raise AssertionError(f"target_{metric} at {t} is {a}, but the value at {later} is {b}")
