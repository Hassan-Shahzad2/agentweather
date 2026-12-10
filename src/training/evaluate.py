"""Train every model family for every target, score them, and pick the best per metric.

Scores are computed on the validation issue hours (and the test block when there is one) at
every horizon; the official numbers are at + 24 h. Wind direction is scored from each family's
sine and cosine forecasts together.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.training import metrics as S
from src.training.data import HORIZONS, NON_NEGATIVE, OFFICIAL, TARGETS, UPPER, Dataset
from src.training.models import is_classifier, make

FAMILIES = ["naive", "climatology", "sarimax", "ridge", "gbm", "lstm"]
# Metrics as reported and registered: wind direction is one metric made of two targets.
METRIC_TARGETS = {"aqi_us": ["aqi_us"], "temp_c": ["temp_c"], "precip_mm": ["precip_mm"],
                  "rain_occurred": ["rain_occurred"], "humidity_pct": ["humidity_pct"],
                  "uv_index": ["uv_index"], "wind_speed_ms": ["wind_speed_ms"],
                  "wind_dir": ["wind_dir_sin", "wind_dir_cos"]}
MARGIN = 0.01       # a new model must be at least 1 % better than the current one


def applicable(family: str, target: str) -> bool:
    return not (family == "sarimax" and is_classifier(target))


def postprocess(target: str, p: np.ndarray, night: np.ndarray | None = None) -> np.ndarray:
    """Physical limits: no negative rain, UV, wind or AQI; humidity at most 100 %; probability
    between 0 and 1; UV 0 at night (night mask from the target hour)."""
    p = np.asarray(p, float).copy()
    if target in NON_NEGATIVE or is_classifier(target):
        p = np.maximum(p, 0)
    if target in UPPER:
        p = np.minimum(p, UPPER[target])
    if is_classifier(target):
        p = np.minimum(p, 1)
    if target in ("wind_dir_sin", "wind_dir_cos"):
        p = np.clip(p, -1, 1)
    if target == "uv_index" and night is not None:
        p = np.where(night, 0.0, p)
    return p


def night_table(ds: Dataset, rows) -> pd.Series:
    """(Lahore hour, month) -> True if the sun is down in every training hour of that slot."""
    f = ds.frame.loc[rows]
    return f.groupby([f["hour_local"], f["month"]])["is_day"].max() == 0


def night_mask(table: pd.Series, rows) -> np.ndarray:
    rows = pd.DatetimeIndex(rows)
    out = np.zeros((len(rows), len(HORIZONS)), bool)
    for j, h in enumerate(HORIZONS):
        t = rows + pd.Timedelta(hours=h)
        keys = pd.MultiIndex.from_arrays([(t.hour + 5) % 24, t.month])
        out[:, j] = table.reindex(keys).fillna(False).to_numpy(dtype=bool)
    return out


@dataclass
class Run:
    models: dict = field(default_factory=dict)        # (family, target) -> fitted model
    predictions: dict = field(default_factory=dict)   # (family, target, split) -> array
    seconds: dict = field(default_factory=dict)       # (family, target) -> fit seconds
    night: pd.Series | None = None


def train_all(ds: Dataset, families=FAMILIES, targets=TARGETS, log=print) -> Run:
    run = Run(night=night_table(ds, ds.rows("train")))
    train = ds.rows("train")
    for target in targets:
        for fam in families:
            if not applicable(fam, target):
                continue
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = make(fam).fit(ds, target, train)
            run.seconds[(fam, target)] = time.time() - t0
            run.models[(fam, target)] = model
            for split in ("validation", "test"):
                rows = ds.rows(split)
                if len(rows):
                    run.predictions[(fam, target, split)] = predict(model, ds, target, rows, run.night)
            log(f"  {target:<14} {fam:<12} fitted in {run.seconds[(fam, target)]:5.1f} s")
    return run


def predict(model, ds: Dataset, target: str, rows, night: pd.Series | None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = model.predict(ds, target, rows)
    return postprocess(target, p, night_mask(night, rows) if night is not None else None)


def score(ds: Dataset, run: Run, split: str = "validation", horizons=HORIZONS) -> pd.DataFrame:
    """Long table: metric, family, split, horizon, n, rmse, mae, r2 (+ brier, pr_auc for rain,
    circular_mae_deg and vector_rmse for wind direction)."""
    rows, out = ds.rows(split), []
    if not len(rows):
        return pd.DataFrame()
    families = sorted({k[0] for k in run.models}, key=FAMILIES.index)
    for metric, targets in METRIC_TARGETS.items():
        for fam in families:
            if any((fam, t, split) not in run.predictions for t in targets):
                continue
            for h in horizons:
                j = HORIZONS.index(h)
                if metric == "wind_dir":
                    ok = (ds.usable["wind_dir_sin"].loc[rows, h] & ds.usable["wind_dir_cos"].loc[rows, h]).to_numpy()
                    ys = ds.labels["wind_dir_sin"].loc[rows, h].to_numpy()[ok]
                    yc = ds.labels["wind_dir_cos"].loc[rows, h].to_numpy()[ok]
                    speed = ds.labels["wind_speed_ms"].loc[rows, h].to_numpy()[ok]
                    ps = run.predictions[(fam, "wind_dir_sin", split)][ok, j]
                    pc = run.predictions[(fam, "wind_dir_cos", split)][ok, j]
                    s = S.direction(ys, yc, ps, pc, speed_true=speed)
                    true = np.degrees(np.arctan2(ys, yc)) % 360
                    pred = np.degrees(np.arctan2(ps, pc)) % 360
                    e = S.angle_error(true, pred)
                    s.update({"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(e.mean()), "r2": np.nan})
                else:
                    t = targets[0]
                    ok = ds.usable[t].loc[rows, h].to_numpy()
                    y = ds.labels[t].loc[rows, h].to_numpy()[ok]
                    p = run.predictions[(fam, t, split)][ok, j]
                    s = (S.probability if is_classifier(t) else S.regression)(y, p)
                out.append({"metric": metric, "family": fam, "split": split, "horizon": h, **s})
    return pd.DataFrame(out)


def primary(metric: str) -> str:
    return S.PRIMARY[metric]


def best_per_metric(table: pd.DataFrame, horizon: int = OFFICIAL) -> pd.DataFrame:
    """Best family per metric on validation at the official horizon, and its gain over naive."""
    rows = []
    t = table[(table["split"] == "validation") & (table["horizon"] == horizon)]
    for metric, g in t.groupby("metric", sort=False):
        key = primary(metric)
        g = g.set_index("family")
        candidates = g.drop(index=[f for f in ("naive", "climatology") if f in g.index])
        best = candidates[key].idxmin()
        base = g.loc["naive", key]
        rows.append({"metric": metric, "best_family": best, "score": key,
                     "best": float(candidates.loc[best, key]), "naive": float(base),
                     "skill_vs_naive_pct": float(100 * (1 - candidates.loc[best, key] / base)),
                     "beats_naive": bool(candidates.loc[best, key] < base)})
    return pd.DataFrame(rows)
