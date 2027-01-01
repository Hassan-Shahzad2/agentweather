"""Training pipeline (brief §5): features and targets from the Feature Store -> train every model
family -> score -> Model Registry with the replace-only-if-better rule.

    python -m pipelines.train                          # daily run: rolling window, Hopsworks registry
    python -m pipelines.train --report                 # fixed split: tables, figures, SHAP (reports/models)
    python -m pipelines.train --source cache --registry local   # offline, from the EDA cache
    python -m pipelines.train --families naive,ridge   # a quick subset

Daily run (and every run the Drift Agent asks for):
1. Validation = the newest 180 days that have labels, training = everything before (24 h gap).
   Every family is trained on the training part and scored on validation (out of sample).
2. Choose the family: the current production family stays unless another family is at least
   1 % better on the same validation window and beats the naive baseline.
3. Refit the chosen family on ALL labelled hours (training + validation) and deploy that. So
   the deployed model has also learnt the newest conditions, including any that caused drift;
   the validation scores stored with it are the out-of-sample ones from step 1.
4. Store an 80 % forecast range per horizon, from the out-of-sample errors of the newest 90
   validation days (shown around every forecast on the dashboard).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import dataclasses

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


INTERVAL_LEVEL = 0.8          # 80 % range: the 10th and 90th percentile of recent errors
INTERVAL_DAYS = 90


def all_labelled(ds: D.Dataset) -> D.Dataset:
    """The same data with every labelled issue hour (train, gap, validation) used for fitting."""
    split = ds.split.where(~ds.split.isin(["train", "gap", "validation"]), "train")
    return dataclasses.replace(ds, split=split)


def refit(ds: D.Dataset, family: str, targets: list[str], log=print) -> tuple[dict, pd.Series, pd.Index]:
    """Fit `family` again on all labelled hours; returns (models, night table, rows used)."""
    import warnings

    from src.training.models import make

    full = all_labelled(ds)
    rows = full.rows("train")
    models = {}
    for t in targets:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models[t] = make(family).fit(full, t, rows)
        log(f"    refit {t:<14} {family:<8} on {len(rows):,} hours in {time.time() - t0:.0f} s")
    return models, E.night_table(full, rows), rows


def _signed_angle(true_deg, pred_deg):
    return (np.asarray(true_deg) - np.asarray(pred_deg) + 180) % 360 - 180


def intervals(ds: D.Dataset, run: E.Run, family: str, metric: str, days: int = INTERVAL_DAYS,
              level: float = INTERVAL_LEVEL) -> dict | None:
    """Offsets to add to a forecast for an `level` range, per horizon, from the out-of-sample
    errors (observed - forecast) of the newest `days` of validation. None for rain probability."""
    if metric == "rain_occurred":
        return None
    rows = ds.rows("validation")
    rows = rows[rows > rows.max() - pd.Timedelta(days=days)] if len(rows) else rows
    if not len(rows):
        return None
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    pos = ds.rows("validation").get_indexer(rows)
    lower, upper = [], []
    for j, h in enumerate(D.HORIZONS):
        if metric == "wind_dir":
            ok = (ds.usable["wind_dir_sin"].loc[rows, h] & ds.usable["wind_dir_cos"].loc[rows, h]).to_numpy()
            ok &= ds.labels["wind_speed_ms"].loc[rows, h].to_numpy() >= 1.0      # direction means little when calm
            true = np.degrees(np.arctan2(ds.labels["wind_dir_sin"].loc[rows, h], ds.labels["wind_dir_cos"].loc[rows, h]))
            ps = run.predictions[(family, "wind_dir_sin", "validation")][pos, j]
            pc = run.predictions[(family, "wind_dir_cos", "validation")][pos, j]
            err = _signed_angle(true.to_numpy(), np.degrees(np.arctan2(ps, pc)))[ok]
        else:
            t = E.METRIC_TARGETS[metric][0]
            ok = ds.usable[t].loc[rows, h].to_numpy()
            err = (ds.labels[t].loc[rows, h].to_numpy() - run.predictions[(family, t, "validation")][pos, j])[ok]
        if len(err) < 20:
            return None
        lower.append(round(float(np.quantile(err, lo_q)), 4))
        upper.append(round(float(np.quantile(err, hi_q)), 4))
    return {"level": level, "days": days, "lower": lower, "upper": upper}


def rescore(ds: D.Dataset, art: Artifact, night) -> float:
    """Primary validation score (+ 24 h) of a registered model on this run's window."""
    run = E.Run(night=night)
    for target, model in art.models.items():
        run.models[(art.family, target)] = model
        run.predictions[(art.family, target, "validation")] = E.predict(model, ds, target, ds.rows("validation"), night)
    t = E.score(ds, run, "validation", horizons=[D.OFFICIAL])
    return float(t[t.metric == art.metric][E.primary(art.metric)].iloc[0])


def family_score(table: pd.DataFrame, metric: str, family: str) -> float | None:
    """Out-of-sample validation score (+ 24 h) of a family trained in this run."""
    r = table[(table.metric == metric) & (table.family == family) & (table.horizon == D.OFFICIAL)]
    return float(r.iloc[0][E.primary(metric)]) if len(r) else None


def choose(metric: str, best_family: str, best_score: float, naive_score: float,
           production_family: str | None, production_score: float | None) -> tuple[str | None, str, str]:
    """(family to deploy or None, decision, reason). The production family stays unless the best
    family beats naive and is at least 1 % better on the same window (decide())."""
    if production_family is None:
        verdict, why = decide(metric, best_score, naive_score, None, E.MARGIN)
        return (best_family, "replaced", why) if verdict == "replaced" else (None, "kept", why)
    verdict, why = decide(metric, best_score, naive_score, production_score, E.MARGIN)
    if verdict == "replaced" and best_family != production_family:
        return best_family, "replaced", f"switched from {production_family} to {best_family}: {why}"
    if production_score is not None and production_score < naive_score:
        return production_family, "replaced", f"kept the {production_family} family ({why}); refit on all data"
    return None, "kept", f"{production_family} no longer beats the naive baseline and no candidate does"


def promote(ds, run, table, best, registry, log=print, refit_fn=refit, deployed: dict | None = None) -> list[dict]:
    decisions = []
    stats = feature_stats(ds)
    train_rows, val_rows = ds.rows("train"), ds.rows("validation")
    for _, b in best.iterrows():
        metric, best_family = b["metric"], b["best_family"]
        current = registry.production(metric)
        prod_family = current.family if current is not None else None
        prod_score = None
        if current is not None:
            prod_score = family_score(table, metric, prod_family)
            if prod_score is None:                     # family not trained in this run
                prod_score = rescore(ds, current, run.night)
        family, verdict, why = choose(metric, best_family, float(b["best"]), float(b["naive"]),
                                      prod_family, prod_score)
        row = {"metric": metric, "decided_ts": now_ts(), "decision": verdict, "reason": why,
               "candidate_family": best_family, "candidate_score": float(b["best"]),
               "naive_score": float(b["naive"]), "score_name": b["score"],
               "production_score": float(prod_score) if prod_score is not None else float("nan"),
               "validation_start": str(val_rows.min()), "validation_end": str(val_rows.max()),
               "version": int(current.meta["version"]) if current is not None else -1}
        if family is not None:
            targets = E.METRIC_TARGETS[metric]
            models, night, fit_rows = refit_fn(ds, family, targets, log=log)
            by_h = table[(table.metric == metric) & (table.family == family)]
            art = Artifact(metric, family, models, {
                "metric": metric, "family": family, "horizons": D.HORIZONS,
                "features": ds.features,
                # the out-of-sample run: what the scores below and the drift reference refer to
                "train_window": [str(train_rows.min()), str(train_rows.max())],
                "validation_window": [str(val_rows.min()), str(val_rows.max())],
                # what the deployed model was fitted on: every labelled hour
                "refit_window": [str(fit_rows.min()), str(fit_rows.max())],
                "validation_scores_h24": scores_h24(table, metric, family),
                "validation_rmse_by_horizon": dict(zip(by_h.horizon.astype(int), by_h.rmse.astype(float))),
                "validation_mae_by_horizon": dict(zip(by_h.horizon.astype(int), by_h.mae.astype(float))),
                "interval": intervals(ds, run, family, metric),
                "naive_score_h24": float(b["naive"]), "primary_score": b["score"],
                "night_table": {f"{k[0]}_{k[1]}": bool(v) for k, v in night.items()},
                "feature_stats": stats,
                "trained_at": pd.Timestamp.now(tz="UTC").isoformat()})
            row["version"] = registry.register(art)
            if deployed is not None:
                deployed[metric] = art
            row["candidate_family"] = family
            row["candidate_score"] = float(family_score(table, metric, family))
        decisions.append(row)
        log(f"  {metric:<14} best {best_family:<8} {b['score']} {b['best']:.4g} (naive {b['naive']:.4g}, "
            f"production {prod_family or '-'} {format(prod_score, '.4g') if prod_score is not None else '-'}) "
            f"-> {verdict}: {why}")
    registry.log_decisions(decisions)
    return decisions


def export_frame(frame: pd.DataFrame) -> bytes:
    """The full training table (features and targets, every hour) for the snapshot, so training
    and inference can go on without the Feature Store. float32 keeps the file small."""
    from src.utils import snapshot as SN

    out = frame.copy()
    floats = out.select_dtypes("float64").columns
    out[floats] = out[floats].astype("float32")
    return SN.parquet_bytes(out)


def backup_frame() -> pd.DataFrame:
    from src.utils import snapshot as SN

    frame = SN.fetch_parquet("dataset.parquet")
    frame.index = pd.to_datetime(frame.index, utc=True)
    floats = frame.select_dtypes("float32").columns
    frame[floats] = frame[floats].astype("float64")
    try:                                   # add the hours collected since the export
        recent = SN.fetch_parquet("recent_features.parquet")
        recent.index = pd.to_datetime(recent.index, utc=True)
        new = recent.loc[recent.index > frame.index.max(), [c for c in frame.columns if c in recent]]
        frame = pd.concat([frame, new]).sort_index()
    except Exception:  # noqa: BLE001
        pass
    return frame


def backup_registry():
    """The snapshot's production models as a local registry; new versions go back to the snapshot."""
    import tempfile

    from src.utils import snapshot as SN

    return LocalRegistry(SN.fetch_models(Path(tempfile.mkdtemp()) / "registry"))


def explain_deployed(ds: D.Dataset, deployed: dict, log=print) -> dict[str, bytes]:
    """SHAP charts for every model deployed today (Ridge, gradient boosting and LSTM), for the
    dashboard's Insights page: shap_<target>_global.png, shap_<target>_local.png, insights.json."""
    import tempfile

    from src.training.explain import explain

    files, summary = {}, {"updated": pd.Timestamp.now(tz="UTC").isoformat(), "targets": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for metric, art in deployed.items():
            if art.family not in ("ridge", "gbm", "lstm"):
                continue
            for t, model in art.models.items():
                suffix = " (sine)" if t.endswith("sin") else " (cosine)" if t.endswith("cos") else ""
                try:
                    s = explain(model, art.family, ds, t, LABELS[metric] + suffix, Path(tmp))
                except Exception as e:  # noqa: BLE001 - an explanation must never fail the training
                    log(f"  SHAP {t}: failed ({type(e).__name__}: {str(e)[:120]})")
                    continue
                summary["targets"][t] = {"metric": metric, "version": art.meta.get("version"), **s}
                for kind in ("global", "local"):
                    files[f"shap_{t}_{kind}.png"] = (Path(tmp) / f"{t}_shap_{kind}.png").read_bytes()
                log(f"  SHAP {t}: {art.family}, top {list(s['top_features'])[:3]}")
    if summary["targets"]:
        files["insights.json"] = json.dumps(summary, default=str).encode()
    return files


def save_models_snapshot(registry, log=print, extra: dict | None = None) -> None:
    """Copy every production model (and `extra` files) outside Hopsworks (src/utils/snapshot.py)."""
    from src.utils import snapshot as SN

    try:
        arts = {m: registry.production(m) for m in E.METRIC_TARGETS}
        arts = {m: a for m, a in arts.items() if a is not None}
        SN.publish({"models.zip": SN.models_zip(arts), "model_meta.json": SN.json_bytes(SN.model_meta(arts)),
                    **(extra or {})}, log=log)
    except Exception as e:  # noqa: BLE001 - the copy must never fail the training run
        log(f"  [snapshot] models not saved: {type(e).__name__}: {str(e)[:200]}")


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
        backup = False
        try:
            frame = load(a.source).drop(columns=["split"])
        except Exception as e:  # noqa: BLE001 - Feature Store down: train from the exported copy
            if a.source != "hopsworks" or a.report:
                raise
            print(f"[fallback] Feature Store unreachable ({type(e).__name__}: {str(e)[:150]}); "
                  "training on the exported dataset in the snapshot")
            frame, backup = backup_frame(), True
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
            if backup:
                registry = backup_registry()
            else:
                registry = HopsworksRegistry() if a.registry == "hopsworks" else LocalRegistry()
            full = E.score(ds, run, "validation")
            deployed = {}
            promote(ds, run, full, best, registry, deployed=deployed)
            if a.registry == "hopsworks":
                extra = explain_deployed(ds, deployed)
                if not backup:
                    extra["dataset.parquet"] = export_frame(frame)
                save_models_snapshot(registry, extra=extra)
        print(f"Done in {time.time() - t0:.0f} s")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
