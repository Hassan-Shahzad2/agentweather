"""Training data: features at issue hour t and labels for t + 1 ... t + 24 hours.

The official labels (t + 24 h) come from `weather_targets` in the Feature Store (Phase 3). The
other horizons are built from the same hourly table, so the forecast can cover the whole next
day (docs/model_choices.md). A check makes sure both agree at + 24 h.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.split import bounds
from src.utils.config import get_settings

HORIZONS = list(range(1, 25))           # forecast hours ahead; + 24 is the official one
OFFICIAL = 24

# What the models learn. Regression targets, then the rain classifier.
REGRESSION = ["aqi_us", "temp_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms",
              "wind_dir_sin", "wind_dir_cos"]
CLASSIFICATION = ["rain_occurred"]
TARGETS = REGRESSION + CLASSIFICATION
# Imputation flag that applies to each target's value
FLAG = {"aqi_us": "aqi_us_imputed", "temp_c": "temp_c_imputed", "precip_mm": "precip_mm_imputed",
        "rain_occurred": "precip_mm_imputed", "humidity_pct": "humidity_pct_imputed",
        "uv_index": "uv_index_imputed", "wind_speed_ms": "wind_speed_ms_imputed",
        "wind_dir_sin": "wind_dir_deg_imputed", "wind_dir_cos": "wind_dir_deg_imputed"}
NON_NEGATIVE = {"aqi_us", "precip_mm", "uv_index", "wind_speed_ms", "humidity_pct"}
UPPER = {"humidity_pct": 100.0, "aqi_us": 500.0}
GAP_HOURS = 24        # hours left out between train and validation (their labels overlap)
MAX_MISSING = 0.5     # features missing in more than half of the training hours are dropped


@dataclass
class Dataset:
    frame: pd.DataFrame                       # hourly table, UTC index, complete hourly range
    features: list[str]                       # model inputs at issue time t
    labels: dict[str, pd.DataFrame]           # target -> (hours x horizons) value at t + h
    usable: dict[str, pd.DataFrame]           # target -> (hours x horizons) True if label usable
    split: pd.Series                          # 'train', 'gap', 'validation', 'test', 'none'
    dropped_features: list[str] = field(default_factory=list)
    label_mismatches: dict = field(default_factory=dict)  # weather_targets vs shifted values

    def rows(self, name: str) -> pd.Index:
        return self.split.index[self.split == name]


def excluded_hours(index: pd.DatetimeIndex, metric: str) -> pd.Series:
    """True for hours listed in data_quality.exclude for this metric (config/settings.yaml)."""
    out = pd.Series(False, index=index)
    for rule in get_settings().get("data_quality", {}).get("exclude", []):
        if rule["metric"] == metric:
            a, b = pd.Timestamp(rule["start"], tz="UTC"), pd.Timestamp(rule["end"], tz="UTC")
            out |= (index >= a) & (index <= b)
    return out


def rolling_bounds(newest: pd.Timestamp, validation_days: int = 180) -> dict:
    """Daily retraining: validate on the newest `validation_days` that have labels, train on
    everything before. No test block (the fixed split's test scores are in the report)."""
    b = bounds()
    hour = pd.Timedelta(hours=1)
    val_end = newest - pd.Timedelta(hours=max(HORIZONS))
    train_end = val_end - pd.Timedelta(days=validation_days)
    return {"train": (b["train"][0], train_end), "validation": (train_end + hour, val_end),
            "test": (val_end + 100 * 365 * pd.Timedelta(days=1), None)}


def label_split(index: pd.DatetimeIndex, b: dict | None = None) -> pd.Series:
    """Split by ISSUE hour, with a 24 h gap after training (a training row at t has labels up to
    t + 24 h, which must not fall in validation)."""
    b = b or bounds()
    out = pd.Series("none", index=index)
    gap_end = b["train"][1] + pd.Timedelta(hours=GAP_HOURS)
    out[(index >= b["train"][0]) & (index <= b["train"][1] - pd.Timedelta(hours=GAP_HOURS))] = "train"
    out[(index > b["train"][1] - pd.Timedelta(hours=GAP_HOURS)) & (index <= b["train"][1])] = "gap"
    out[(index >= gap_end - pd.Timedelta(hours=GAP_HOURS - 1)) & (index <= b["validation"][1])] = "validation"
    out[index >= b["test"][0]] = "test"
    return out


def feature_columns(frame: pd.DataFrame, train_index: pd.Index) -> tuple[list[str], list[str]]:
    skip = {"ts", "computed_ts", "split"}
    cols = [c for c in frame.columns if c not in skip and not c.startswith("target_")
            and not c.endswith("_fill") and not c.endswith("_imputed")
            and pd.api.types.is_numeric_dtype(frame[c])]
    missing = frame.loc[train_index, cols].isna().mean()
    dropped = sorted(missing[missing > MAX_MISSING].index)
    return [c for c in cols if c not in dropped], dropped


def build(frame: pd.DataFrame, horizons=HORIZONS, split_bounds: dict | None = None) -> Dataset:
    """frame: hourly table (features + target_* columns), UTC DatetimeIndex.
    split_bounds: None = the fixed split in settings.yaml; rolling_bounds(...) for daily runs."""
    frame = frame.sort_index()
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    if len(full) != len(frame):
        raise ValueError(f"hourly table has gaps: {len(full) - len(frame)} missing hours")
    split = label_split(frame.index, split_bounds)
    features, dropped = feature_columns(frame, split.index[split == "train"])

    labels, usable = {}, {}
    for t in TARGETS:
        y = pd.DataFrame({h: frame[t].shift(-h) for h in horizons}, index=frame.index)
        bad = frame[FLAG[t]].astype(bool) | excluded_hours(frame.index, t.replace("rain_occurred", "precip_mm"))
        if t == "aqi_us":
            bad |= excluded_hours(frame.index, "aqi_us")
        ok = pd.DataFrame({h: ~bad.shift(-h, fill_value=True) for h in horizons}, index=frame.index)
        labels[t], usable[t] = y, ok & y.notna()

    # The Feature Store labels (weather_targets) should equal ours at + 24 h. A later hourly run
    # can update a recent feature row after its target row was written (live data replaced by
    # final data), so a few recent differences are expected. We trust the feature rows (the
    # observed values, same source for every horizon) and report the differences.
    mismatches = {}
    if OFFICIAL in horizons:
        for t in TARGETS:
            col = f"target_{t}"
            if col in frame:
                both = frame[[col]].join(labels[t][OFFICIAL].rename("ours")).dropna()
                bad = both.index[~np.isclose(both[col], both["ours"], atol=1e-6)]
                if len(bad):
                    mismatches[t] = {"hours": int(len(bad)), "first": str(bad.min()), "last": str(bad.max())}
    return Dataset(frame, features, labels, usable, split, dropped, mismatches)
