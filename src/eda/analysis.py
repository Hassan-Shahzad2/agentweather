"""EDA calculations (no plotting): pure functions on the hourly table, unit-tested.

The table is indexed by UTC hour and has the columns written to weather_features plus the
target_* columns of weather_targets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.aqi import pm10_to_aqi, pm25_to_aqi

# metric -> (label, unit)
METRICS = {
    "aqi_us": ("US AQI", "index"),
    "temp_c": ("Temperature", "°C"),
    "precip_mm": ("Precipitation", "mm/h"),
    "humidity_pct": ("Relative humidity", "%"),
    "uv_index": ("UV index", "index"),
    "wind_speed_ms": ("Wind speed", "m/s"),
}
# Physically possible ranges: values outside are errors, values inside are real events.
PHYSICAL = {"aqi_us": (0, 500), "temp_c": (-5, 52), "precip_mm": (0, 150),
            "humidity_pct": (0, 100), "uv_index": (0, 16), "wind_speed_ms": (0, 60)}
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "summer",
           6: "summer", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "autumn", 11: "autumn"}


def summary(s: pd.Series) -> dict:
    s = s.dropna()
    q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"count": int(s.size), "mean": float(s.mean()), "median": float(q[0.5]),
            "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
            "p01": float(q[0.01]), "p05": float(q[0.05]), "p25": float(q[0.25]),
            "p75": float(q[0.75]), "p95": float(q[0.95]), "p99": float(q[0.99]),
            "skew": float(s.skew())}


def missingness(df: pd.DataFrame, metric: str) -> dict:
    """Share of hours the main source did not give (and how each was filled)."""
    fill = df.get(f"{metric}_fill")
    out = {"imputed_share": float(df[f"{metric}_imputed"].mean())}
    if fill is not None:
        counts = fill.replace("", "observed").value_counts(normalize=True)
        out["fill_methods"] = {k: round(float(v), 6) for k, v in counts.items()}
    return out


def profiles(df: pd.DataFrame, metric: str) -> tuple[pd.Series, pd.Series]:
    """Mean by local hour of day (0-23) and by month (1-12)."""
    return df.groupby("hour_local")[metric].mean(), df.groupby("month")[metric].mean()


def outliers(df: pd.DataFrame, metric: str, k: float = 3.0, top: int = 5) -> dict:
    """IQR rule (k * IQR beyond the quartiles). Each extreme is judged: outside the physical
    range -> error; inside it -> a real event (smog episode, storm, heat wave)."""
    s = df[metric].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    flagged = s[(s < lo) | (s > hi)]
    pmin, pmax = PHYSICAL[metric]
    errors = s[(s < pmin) | (s > pmax)]
    biggest = s.nlargest(top)
    return {"iqr_k": k, "low": float(lo), "high": float(hi), "count": int(flagged.size),
            "share": float(flagged.size / max(s.size, 1)), "physical_errors": int(errors.size),
            "largest": [{"time": str(t), "value": float(v)} for t, v in biggest.items()]}


def acf_pacf(s: pd.Series, nlags: int = 72) -> tuple[np.ndarray, np.ndarray]:
    from statsmodels.tsa.stattools import acf, pacf

    x = s.interpolate(limit_direction="both").to_numpy()
    return acf(x, nlags=nlags, fft=True), pacf(x, nlags=nlags, method="ywm")


def adf(s: pd.Series, maxlag: int = 48) -> dict:
    """Augmented Dickey-Fuller test. p < 0.05: no unit root, the series is stationary."""
    from statsmodels.tsa.stattools import adfuller

    x = s.interpolate(limit_direction="both").to_numpy()
    stat, p, used, n, crit, _ = adfuller(x, maxlag=maxlag, autolag="AIC", result_object=False)
    return {"statistic": float(stat), "p_value": float(p), "lags_used": int(used),
            "stationary_5pct": bool(p < 0.05), "critical_5pct": float(crit["5%"])}


def target_correlations(df: pd.DataFrame, metric: str, top: int = 15) -> pd.DataFrame:
    """Spearman correlation of every numeric feature with target_<metric> (value 24 h later)."""
    target = f"target_{metric}"
    skip = {"ts", "computed_ts", "split", "target_time"}
    cols = [c for c in df.columns if c not in skip and not c.startswith("target_")
            and pd.api.types.is_numeric_dtype(df[c]) and not c.endswith("_imputed")]
    sub = df[cols + [target]].dropna(subset=[target])
    corr = sub[cols].corrwith(sub[target], method="spearman").dropna()
    order = corr.abs().sort_values(ascending=False).index[:top]
    return pd.DataFrame({"feature": order, "spearman": corr[order].to_numpy()})


def lag_correlations(df: pd.DataFrame, metric: str, lags=(0, 1, 2, 3, 6, 12, 23, 24, 48, 168)) -> dict:
    """Correlation of the value at t - lag with the target (value at t + 24 h)."""
    y = df[f"target_{metric}"]
    return {int(k): float(df[metric].shift(k).corr(y)) for k in lags}


def compare_sources(df: pd.DataFrame, a: str, b: str) -> dict:
    """Two sources of the same quantity on the hours both have."""
    both = df[[a, b]].dropna()
    if both.empty:
        return {"hours": 0}
    d = both[b] - both[a]
    return {"hours": int(len(both)), "pearson": float(both[a].corr(both[b])),
            "mean_difference": float(d.mean()), "mean_abs_difference": float(d.abs().mean()),
            "first": str(both.index.min()), "last": str(both.index.max())}


def dominant_pollutant(df: pd.DataFrame) -> dict:
    """Which pollutant sets the US AQI: compare the PM2.5 and PM10 sub-indices (24 h means)."""
    m25 = df["pm2_5"].rolling(24, min_periods=18).mean().map(pm25_to_aqi)
    m10 = df["pm10"].rolling(24, min_periods=18).mean().map(pm10_to_aqi)
    ok = m25.notna() & m10.notna()
    pm25_wins = (m25[ok] >= m10[ok])
    by_season = pm25_wins.groupby(df.loc[ok, "month"].map(SEASONS)).mean()
    return {"hours": int(ok.sum()), "pm2_5_share": float(pm25_wins.mean()),
            "pm2_5_share_by_season": {k: float(v) for k, v in by_season.items()}}


def rain_stats(df: pd.DataFrame) -> dict:
    r = df["rain_occurred"]
    return {"rain_hour_share": float(r.mean()), "zero_mm_share": float((df["precip_mm"] == 0).mean()),
            "imbalance_ratio": float((1 - r.mean()) / max(r.mean(), 1e-9)),
            "rain_share_by_month": {int(k): float(v) for k, v in r.groupby(df["month"]).mean().items()},
            "mean_mm_when_raining": float(df.loc[r == 1, "precip_mm"].mean())}


def uv_stats(df: pd.DataFrame) -> dict:
    night = df["is_day"] == 0
    noon = df[(df["hour_local"] >= 11) & (df["hour_local"] <= 13)]
    return {"night_hours": int(night.sum()), "night_max": float(df.loc[night, "uv_index"].max()),
            "night_nonzero_share": float((df.loc[night, "uv_index"] > 0.05).mean()),
            "midday_mean_by_season": {k: float(v) for k, v in
                                      noon.groupby(noon["month"].map(SEASONS))["uv_index"].mean().items()}}


def wind_rose(df: pd.DataFrame, sectors: int = 16, speeds=(0, 1, 2, 4, 6, 100)) -> pd.DataFrame:
    """Share of hours per direction sector (rows) and speed class (columns). Directions are
    binned, never averaged."""
    width = 360 / sectors
    sector = ((df["wind_dir_deg"] + width / 2) % 360 // width).astype(int)
    speed = pd.cut(df["wind_speed_ms"], bins=list(speeds), right=False, include_lowest=True)
    table = pd.crosstab(sector, speed, normalize=True)
    return table.reindex(range(sectors), fill_value=0.0)


def mean_direction(deg: pd.Series) -> float:
    """Circular mean of directions in degrees (via sine and cosine)."""
    r = np.deg2rad(deg.dropna())
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def temp_humidity(df: pd.DataFrame) -> dict:
    by = df.groupby(df["month"].map(SEASONS))[["temp_c", "humidity_pct"]].corr().unstack()
    return {"pearson": float(df["temp_c"].corr(df["humidity_pct"])),
            "by_season": {k: float(v) for k, v in by[("temp_c", "humidity_pct")].items()}}


def pm_glitches(df: pd.DataFrame, floor: float = 3.0, min_hours: int = 6) -> list[dict]:
    """Runs of hours where the model PM2.5 is near zero. Lahore never has PM2.5 below about
    3 µg/m³ for hours, so such runs are source errors (CAMS), not clean air. US AQI uses a 24 h
    mean, so it stays wrong until 24 h after the run ends."""
    low = df["pm2_5"] < floor
    runs, start, prev = [], None, None
    for t, v in low.items():
        if v and start is None:
            start = t
        if not v and start is not None:
            runs.append((start, prev))
            start = None
        prev = t
    if start is not None:
        runs.append((start, prev))
    out = []
    for a, b in runs:
        hours = int((b - a) / pd.Timedelta(hours=1)) + 1
        if hours >= min_hours:
            out.append({"start": str(a), "end": str(b), "hours": hours,
                        "aqi_affected_until": str(b + pd.Timedelta(hours=24))})
    return out
