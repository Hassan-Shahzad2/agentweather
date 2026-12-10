"""Build the EDA report: one figure set per metric, cross-metric figures, tables and a JSON
summary. Everything is computed on TRAINING hours only (src/features/split.py), except the
source comparison, which needs the newest hours (AQICN only exists since the hourly job).

Output (reports/eda/): figures/*.png, tables/*.csv, summary.json. The dashboard (Phase 9) and
docs/eda_summary.md read these files.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eda import analysis as A  # noqa: E402

BLUE, ORANGE, GREY, RED = "#2f6db5", "#e07b28", "#8a8a8a", "#c0392b"
MONTHS = list("JFMAMJJASOND")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def metric_figure(df: pd.DataFrame, metric: str, path: Path) -> None:
    """Time series (imputed hours in red), daily profile, monthly profile, histogram + box plot."""
    label, unit = A.METRICS[metric]
    fig = plt.figure(figsize=(11, 7))
    g = fig.add_gridspec(3, 3)
    ax = fig.add_subplot(g[0, :])
    daily = df[metric].resample("D").mean()
    ax.plot(df.index, df[metric], color=BLUE, lw=0.25, alpha=0.5, label="hourly")
    ax.plot(daily.index, daily, color=BLUE, lw=1.0, label="daily mean")
    imp = df[df[f"{metric}_imputed"] == 1]
    if len(imp):
        ax.scatter(imp.index, imp[metric], s=8, color=RED, zorder=3, label=f"imputed ({len(imp)} h)")
    ax.set_title(f"{label} — training hours ({df.index.min():%d %b %Y} to {df.index.max():%d %b %Y})")
    ax.set_ylabel(unit)
    ax.legend(loc="upper left", fontsize=7, ncol=3)

    hourly, monthly = A.profiles(df, metric)
    ax = fig.add_subplot(g[1, 0])
    ax.plot(hourly.index, hourly.values, marker="o", ms=3, color=BLUE)
    ax.set_title("Daily profile (mean by local hour)")
    ax.set_xlabel("hour (Lahore time)")
    ax.set_ylabel(unit)
    ax.set_xticks(range(0, 24, 3))

    ax = fig.add_subplot(g[1, 1])
    ax.bar(monthly.index, monthly.values, color=BLUE)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_title("Seasonal profile (mean by month)")
    ax.set_ylabel(unit)

    ax = fig.add_subplot(g[1, 2])
    heat = df.pivot_table(index="hour_local", columns="month", values=metric, aggfunc="mean")
    im = ax.imshow(heat, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(0, 24, 6))
    ax.set_title("Hour × month")
    ax.set_ylabel("hour")
    fig.colorbar(im, ax=ax, label=unit)

    ax = fig.add_subplot(g[2, :2])
    ax.hist(df[metric].dropna(), bins=80, color=BLUE)
    ax.set_title("Distribution")
    ax.set_xlabel(unit)
    ax.set_ylabel("hours")
    ax = fig.add_subplot(g[2, 2])
    ax.boxplot(df[metric].dropna(), vert=False, whis=3.0, flierprops={"ms": 2, "alpha": 0.3})
    ax.set_title("Box plot (whiskers 3 × IQR)")
    ax.set_xlabel(unit)
    ax.set_yticks([])
    _save(fig, path)


def acf_figure(df: pd.DataFrame, metric: str, path: Path, nlags: int = 72) -> dict:
    a, p = A.acf_pacf(df[metric], nlags)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    for ax, vals, name in zip(axes, (a, p), ("ACF", "PACF")):
        ax.bar(range(len(vals)), vals, width=0.6, color=BLUE)
        for x in (24, 48, 72):
            ax.axvline(x, color=ORANGE, lw=0.8, ls="--")
        band = 1.96 / np.sqrt(df[metric].notna().sum())
        ax.axhspan(-band, band, color=GREY, alpha=0.2)
        ax.set_title(f"{A.METRICS[metric][0]}: {name} (lags in hours; dashed = 24, 48, 72)")
        ax.set_xlabel("lag (h)")
    _save(fig, path)
    return {"acf": {k: float(a[k]) for k in (1, 2, 3, 6, 12, 24, 48, 72)},
            "pacf": {k: float(p[k]) for k in (1, 2, 3, 24, 25, 48)}}


def target_corr_figure(table: pd.DataFrame, metric: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    t = table.iloc[::-1]
    ax.barh(t["feature"], t["spearman"], color=[BLUE if v >= 0 else ORANGE for v in t["spearman"]])
    ax.set_title(f"Features most related to {A.METRICS[metric][0]} 24 h later (Spearman)")
    ax.set_xlim(-1, 1)
    _save(fig, path)


def build_report(df: pd.DataFrame, out: Path) -> dict:
    figs, tables = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    train = df[df["split"] == "train"]
    summary = {"rows": {k: int(v) for k, v in df["split"].value_counts().items()},
               "train_window": [str(train.index.min()), str(train.index.max())], "metrics": {}}

    for m in A.METRICS:
        print(f"EDA: {m}")
        s = {"summary": A.summary(train[m]), "missingness": A.missingness(train, m),
             "outliers": A.outliers(train, m), "adf": A.adf(train[m]),
             "lag_correlation_with_target": A.lag_correlations(train, m)}
        metric_figure(train, m, figs / f"{m}.png")
        s["autocorrelation"] = acf_figure(train, m, figs / f"{m}_acf.png")
        corr = A.target_correlations(train, m)
        corr.to_csv(tables / f"{m}_target_correlations.csv", index=False)
        target_corr_figure(corr, m, figs / f"{m}_target_corr.png")
        s["top_target_correlations"] = dict(zip(corr["feature"].head(8), corr["spearman"].head(8).round(3)))
        hourly, monthly = A.profiles(train, m)
        pd.DataFrame({"hour_local": hourly.index, "mean": hourly.values}).to_csv(
            tables / f"{m}_by_hour.csv", index=False)
        pd.DataFrame({"month": monthly.index, "mean": monthly.values}).to_csv(
            tables / f"{m}_by_month.csv", index=False)
        summary["metrics"][m] = s

    print("EDA: metric-specific checks")
    summary["aqi"] = {"sources_vs_open_meteo": {
        "openweather_us_aqi": A.compare_sources(df, "aqi_us", "owm_us_aqi"),
        "aqicn_aqi": A.compare_sources(df, "aqi_us", "aqicn_aqi")},
        "dominant_pollutant": A.dominant_pollutant(train),
        "pm_glitches": A.pm_glitches(df)}
    aqi_sources_figure(df, figs / "aqi_sources.png")
    summary["rain"] = A.rain_stats(train)
    rain_figure(train, figs / "rain.png")
    summary["uv"] = A.uv_stats(train)
    summary["wind"] = {"mean_direction_deg": A.mean_direction(train["wind_dir_deg"]),
                       "calm_share_below_1ms": float((train["wind_speed_ms"] < 1).mean())}
    rose = A.wind_rose(train)
    rose.to_csv(tables / "wind_rose.csv")
    wind_rose_figure(rose, figs / "wind_rose.png")
    summary["temp_humidity"] = A.temp_humidity(train)
    temp_humidity_figure(train, figs / "temp_humidity.png")
    corr = correlation_figure(train, figs / "correlation_heatmap.png")
    corr.to_csv(tables / "correlation_matrix.csv")

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"EDA report written to {out}: {len(list(figs.glob('*.png')))} figures")
    return summary


def aqi_sources_figure(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    both = df[["aqi_us", "owm_us_aqi"]].dropna()
    ax = axes[0]
    ax.hexbin(both["aqi_us"], both["owm_us_aqi"], gridsize=50, cmap="Blues", mincnt=1)
    ax.plot([0, 500], [0, 500], color=ORANGE, lw=1)
    ax.set_xlabel("Open-Meteo US AQI (target)")
    ax.set_ylabel("OpenWeather PM -> US AQI")
    ax.set_title(f"Same hours, two sources ({len(both):,} h)")
    ax = axes[1]
    m = df[["aqi_us", "owm_us_aqi", "aqicn_aqi"]].resample("MS").mean()
    for c, col, name in (("aqi_us", BLUE, "Open-Meteo"), ("owm_us_aqi", ORANGE, "OpenWeather"),
                         ("aqicn_aqi", RED, "AQICN Amritsar")):
        ax.plot(m.index, m[c], color=col, label=name, marker="o" if c == "aqicn_aqi" else None, ms=3)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax.set_title("Monthly mean US AQI by source")
    ax.set_ylabel("US AQI")
    ax.legend(fontsize=7)
    _save(fig, path)


def rain_figure(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    share = df.groupby("month")["rain_occurred"].mean() * 100
    axes[0].bar(share.index, share.values, color=BLUE)
    axes[0].set_xticks(range(1, 13), MONTHS)
    axes[0].set_ylabel("% of hours with rain (≥ 0.1 mm)")
    axes[0].set_title("Rain hours by month")
    wet = df.loc[df["precip_mm"] > 0, "precip_mm"]
    axes[1].hist(wet, bins=np.logspace(-1, np.log10(max(wet.max(), 1)), 40), color=BLUE)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("mm/h (hours with any rain, log scale)")
    axes[1].set_ylabel("hours")
    axes[1].set_title(f"Amounts when it rains ({(df['precip_mm'] == 0).mean():.0%} of hours are 0 mm)")
    _save(fig, path)


def wind_rose_figure(rose: pd.DataFrame, path: Path) -> None:
    n = len(rose)
    theta = np.deg2rad(np.arange(n) * 360 / n)
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    bottom = np.zeros(n)
    colours = plt.cm.viridis(np.linspace(0.1, 0.9, rose.shape[1]))
    for col, c in zip(rose.columns, colours):
        vals = rose[col].to_numpy() * 100
        ax.bar(theta, vals, width=2 * np.pi / n * 0.9, bottom=bottom, color=c,
               label=f"{col.left:g}–{col.right:g} m/s" if col.right < 100 else f"≥ {col.left:g} m/s")
        bottom += vals
    ax.set_title("Wind rose: % of hours by direction (from) and speed")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.15, -0.15), fontsize=7)
    _save(fig, path)


def temp_humidity_figure(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    hb = ax.hexbin(df["temp_c"], df["humidity_pct"], gridsize=45, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="hours")
    ax.set_xlabel("temperature (°C)")
    ax.set_ylabel("relative humidity (%)")
    ax.set_title(f"Temperature vs humidity (r = {df['temp_c'].corr(df['humidity_pct']):.2f})")
    _save(fig, path)


def correlation_figure(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    cols = list(A.METRICS) + ["rain_occurred", "wind_dir_sin", "wind_dir_cos", "pm2_5", "pm10",
                              "dew_point_c", "pressure_hpa", "cloud_cover_pct", "wind_gust_ms"]
    corr = df[[c for c in cols if c in df]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.1f}", ha="center", va="center", fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title("Correlation across the six metrics and main features (training hours)")
    _save(fig, path)
    return corr
