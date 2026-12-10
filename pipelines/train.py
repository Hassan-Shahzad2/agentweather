"""Training pipeline (brief §5): features and targets from the Feature Store -> train every model
family -> score -> Model Registry with the replace-only-if-better rule.

    python -m pipelines.train                          # daily run: rolling window, Hopsworks registry
    python -m pipelines.train --report                 # fixed split: tables, figures, SHAP (reports/models)
    python -m pipelines.train --source cache --registry local   # offline, from the EDA cache
    python -m pipelines.train --families naive,ridge   # a quick subset

Daily run: validation = the newest 180 days that have labels, training = everything before
(with a 24 h gap). The current production model of each metric is re-scored on the SAME window
and replaced only if the new best model beats it by at least 1 % and beats the naive baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.load import load
from src.training import data as D
from src.training import evaluate as E
from src.training.registry import Artifact, HopsworksRegistry, LocalRegistry, decide, now_ts

REPORT = Path("reports/models")
LABELS = {"aqi_us": "US AQI", "temp_c": "Temperature", "precip_mm": "Precipitation (mm)",
          "rain_occurred": "Rain probability", "humidity_pct": "Humidity", "uv_index": "UV index",
          "wind_speed_ms": "Wind speed", "wind_dir": "Wind direction"}


def feature_stats(ds: D.Dataset) -> dict:
    """Training distribution of every input and target: the Drift Agent compares live data
    with these (Phase 7)."""
    f = ds.frame.loc[ds.rows("train")]
    cols = list(dict.fromkeys(ds.features + [t for t in D.TARGETS if t in f]))
    q = f[cols].quantile([i / 10 for i in range(11)])
    return {c: {"mean": float(f[c].mean()), "std": float(f[c].std()),
                "deciles": [float(x) for x in q[c].to_numpy()]} for c in cols if f[c].notna().any()}


def scores_h24(table: pd.DataFrame, metric: str, family: str) -> dict:
    r = table[(table.metric == metric) & (table.family == family) & (table.horizon == D.OFFICIAL)]
    return {k: v for k, v in r.iloc[0].to_dict().items() if k not in ("metric", "family", "split", "horizon")}


def rescore(ds: D.Dataset, art: Artifact, night) -> float:
    """Primary validation score (+ 24 h) of a registered model on this run's window."""
    run = E.Run(night=night)
    for target, model in art.models.items():
        run.models[(art.family, target)] = model
        run.predictions[(art.family, target, "validation")] = E.predict(model, ds, target, ds.rows("validation"), night)
    t = E.score(ds, run, "validation", horizons=[D.OFFICIAL])
    return float(t[t.metric == art.metric][E.primary(art.metric)].iloc[0])


def promote(ds, run, table, best, registry, log=print) -> list[dict]:
    decisions = []
    stats = feature_stats(ds)
    train_rows, val_rows = ds.rows("train"), ds.rows("validation")
    for _, b in best.iterrows():
        metric, family = b["metric"], b["best_family"]
        current = registry.production(metric)
        current_score = rescore(ds, current, run.night) if current is not None else None
        verdict, why = decide(metric, b["best"], b["naive"], current_score, E.MARGIN)
        row = {"metric": metric, "decided_ts": now_ts(), "decision": verdict, "reason": why,
               "candidate_family": family, "candidate_score": float(b["best"]),
               "naive_score": float(b["naive"]), "score_name": b["score"],
               "production_score": float(current_score) if current_score is not None else float("nan"),
               "validation_start": str(val_rows.min()), "validation_end": str(val_rows.max()),
               "version": int(current.meta["version"]) if current is not None else -1}
        if verdict == "replaced":
            by_h = table[(table.metric == metric) & (table.family == family)]
            art = Artifact(metric, family, {t: run.models[(family, t)] for t in E.METRIC_TARGETS[metric]}, {
                "metric": metric, "family": family, "horizons": D.HORIZONS,
                "features": ds.features, "train_window": [str(train_rows.min()), str(train_rows.max())],
                "validation_window": [str(val_rows.min()), str(val_rows.max())],
                "validation_scores_h24": scores_h24(table, metric, family),
                "validation_rmse_by_horizon": dict(zip(by_h.horizon.astype(int), by_h.rmse.astype(float))),
                "naive_score_h24": float(b["naive"]), "primary_score": b["score"],
                "night_table": {f"{k[0]}_{k[1]}": bool(v) for k, v in run.night.items()},
                "feature_stats": stats,
                "trained_at": pd.Timestamp.now(tz="UTC").isoformat()})
            row["version"] = registry.register(art)
        decisions.append(row)
        log(f"  {metric:<14} {family:<8} {b['score']} {b['best']:.4g} (naive {b['naive']:.4g}, "
            f"production {format(current_score, '.4g') if current_score is not None else '-'}) -> {verdict}: {why}")
    registry.log_decisions(decisions)
    return decisions


# ---------- report (fixed split) ----------

def report(ds: D.Dataset, run: E.Run, out: Path = REPORT, explain: bool = True) -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([E.score(ds, run, "validation"), E.score(ds, run, "test")], ignore_index=True)
    table.to_csv(out / "results_all_horizons.csv", index=False)
    h24 = table[table.horizon == D.OFFICIAL].drop(columns="horizon")
    h24.to_csv(out / "results_h24.csv", index=False)
    best = E.best_per_metric(table)
    best.to_csv(out / "best_models.csv", index=False)
    pd.Series({f"{f}/{t}": s for (f, t), s in run.seconds.items()}).to_csv(out / "fit_seconds.csv", header=["seconds"])

    # Skill vs naive at + 24 h (validation): positive = better than the baseline
    v = h24[h24.split == "validation"]
    fams = [f for f in E.FAMILIES if f in set(v.family) and f != "naive"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(fams)
    metrics = list(E.METRIC_TARGETS)
    for i, fam in enumerate(fams):
        vals = []
        for m in metrics:
            key = E.primary(m)
            g = v[v.metric == m].set_index("family")
            vals.append(100 * (1 - g.loc[fam, key] / g.loc["naive", key]) if fam in g.index else np.nan)
        ax.bar(np.arange(len(metrics)) + i * width, vals, width, label=fam)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(metrics)) + width * (len(fams) - 1) / 2, [LABELS[m] for m in metrics], rotation=20)
    ax.set_ylabel("% better than naive (primary score)")
    ax.set_title("Validation skill at + 24 h vs the naive baseline (value 24 h before)")
    ax.legend(fontsize=7, ncol=len(fams))
    ax.set_ylim(max(-100, np.nanmin(ax.get_ylim()[0])), None)
    fig.tight_layout()
    fig.savefig(out / "skill_vs_naive.png", dpi=110)
    plt.close(fig)

    # Error by horizon, best family vs naive
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, (_, b) in zip(axes.ravel(), best.iterrows()):
        key = b["score"]
        for fam, col in ((b["best_family"], "#2f6db5"), ("naive", "#8a8a8a")):
            g = table[(table.metric == b["metric"]) & (table.family == fam) & (table.split == "validation")]
            ax.plot(g.horizon, g[key], label=fam, color=col)
        ax.set_title(LABELS[b["metric"]], fontsize=9)
        ax.set_xlabel("hours ahead")
        ax.set_ylabel(key, fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle("Validation error by forecast horizon")
    fig.tight_layout()
    fig.savefig(out / "error_by_horizon.png", dpi=110)
    plt.close(fig)

    shap_summary = {}
    if explain:
        from src.training.explain import explain as shap_explain

        for metric, targets in E.METRIC_TARGETS.items():
            g = v[v.metric == metric].set_index("family")
            key = E.primary(metric)
            tab = [f for f in ("ridge", "gbm") if f in g.index]
            if not tab:
                continue
            fam = g.loc[tab, key].idxmin()                  # the better tabular model
            for t in targets:
                suffix = " (sine)" if t.endswith("sin") else " (cosine)" if t.endswith("cos") else ""
                s = shap_explain(run.models[(fam, t)], fam, ds, t, LABELS[metric] + suffix, out / "shap")
                shap_summary[t] = s
                print(f"  SHAP {t}: {fam}, top {list(s['top_features'])[:3]}")
    (out / "summary.json").write_text(json.dumps({
        "split": {s: [str(ds.rows(s).min()), str(ds.rows(s).max())] for s in ("train", "validation", "test")
                  if len(ds.rows(s))},
        "best": best.to_dict("records"), "label_mismatches": ds.label_mismatches,
        "dropped_features": ds.dropped_features}, indent=2, default=str))
    return best


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather training pipeline")
    p.add_argument("--source", choices=["hopsworks", "cache"], default="hopsworks")
    p.add_argument("--registry", choices=["hopsworks", "local"], default="hopsworks")
    p.add_argument("--report", action="store_true", help="fixed split: tables, figures and SHAP")
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--families", default=",".join(E.FAMILIES))
    p.add_argument("--validation-days", type=int, default=180)
    a = p.parse_args(argv)
    t0 = time.time()
    families = [f for f in a.families.split(",") if f]
    if "naive" not in families:
        families = ["naive"] + families
    try:
        frame = load(a.source).drop(columns=["split"])
        print(f"Loaded {len(frame):,} hours ({frame.index.min()} -> {frame.index.max()})")
        if a.report:
            ds = D.build(frame)
            print(f"Fixed split: {ds.split.value_counts().to_dict()}; {len(ds.features)} features")
            run = E.train_all(ds, families)
            best = report(ds, run, explain=not a.no_shap)
            print(best.to_string(index=False))
        else:
            ds = D.build(frame, split_bounds=D.rolling_bounds(frame.index.max(), a.validation_days))
            print(f"Rolling split: train {ds.rows('train').min()} -> {ds.rows('train').max()}, "
                  f"validation {ds.rows('validation').min()} -> {ds.rows('validation').max()}")
            run = E.train_all(ds, families)
            table = E.score(ds, run, "validation", horizons=[D.OFFICIAL])
            best = E.best_per_metric(table)
            registry = HopsworksRegistry() if a.registry == "hopsworks" else LocalRegistry()
            full = E.score(ds, run, "validation")
            promote(ds, run, full, best, registry)
        print(f"Done in {time.time() - t0:.0f} s")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
