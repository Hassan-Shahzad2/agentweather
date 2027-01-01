"""Explainability with SHAP, for every metric at + 24 h.

- Gradient boosting: TreeExplainer. Ridge / logistic regression: LinearExplainer.
- LSTM: GradientExplainer (expected gradients) on the network's + 24 h output. The network
  reads the last 72 hours of 19 series; each series' contributions are summed over those 72
  hours, so the chart shows which input series drive the forecast.
- Global: mean |SHAP value| per feature over a sample of validation hours (bar chart).
- Local: one forecast (the newest validation hour) broken down into feature contributions.
SARIMAX only uses the target's own past, so it has no input features to explain.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.training.data import Dataset  # noqa: E402
from src.training.models import is_classifier  # noqa: E402

BLUE, ORANGE = "#2f6db5", "#e07b28"


def shap_values(model, family: str, ds: Dataset, target: str, rows, background_rows, h: int = 24):
    """(values (n, features), base value, inputs (n, features), feature names)."""
    import shap

    if family == "gbm":
        X = model.explain_input(ds, rows, h)
        names = model.feature_names
        explainer = shap.TreeExplainer(model.model)
        sv = explainer(X)
        vals = sv.values[..., 1] if sv.values.ndim == 3 else sv.values
        base = np.ravel(sv.base_values)[0] if np.ndim(sv.base_values) else sv.base_values
        return vals, float(base), X, names
    if family == "ridge":
        est, prep = model.explain_model(target, h)
        from src.training.models import _matrix

        X = prep(_matrix(ds, rows, model.features))
        B = prep(_matrix(ds, background_rows, model.features))
        explainer = shap.LinearExplainer(est, B)
        sv = explainer(X)
        return sv.values, float(np.ravel(sv.base_values)[0]), X, list(model.features)
    if family == "lstm":
        return _lstm_shap(model, ds, target, rows, background_rows, h)
    raise ValueError(f"no SHAP explainer for {family}")


def _lstm_shap(model, ds: Dataset, target: str, rows, background_rows, h: int = 24):
    import shap
    import torch

    X = model._inputs(ds)
    xs = torch.from_numpy(model._windows(X, ds.frame.index.get_indexer(rows)))
    xb = torch.from_numpy(model._windows(X, ds.frame.index.get_indexer(background_rows)))
    net = model.net
    net.eval()

    class AtHorizon(torch.nn.Module):            # one output: the + h hour (log-odds for rain)
        def forward(self, x):
            return net(x)[:, h - 1:h]

    head = AtHorizon()
    sv = shap.GradientExplainer(head, xb).shap_values(xs)
    sv = np.asarray(sv[0] if isinstance(sv, list) else sv)
    sv = sv.reshape(sv.shape[0], sv.shape[1], sv.shape[2])            # (n, 72 hours, series)
    scale = 1.0 if model.classifier else model.y_std
    with torch.no_grad():
        base = float(head(xb).mean()) * scale + (0.0 if model.classifier else model.y_mean)
    vals = sv.sum(axis=1) * scale                                     # per series, summed over 72 h
    names = [f"{c} (last 72 h)" for c in model.cols]
    return vals, base, xs[:, -1, :].numpy(), names


def explain(model, family: str, ds: Dataset, target: str, label: str, out: Path,
            n: int = 600, top: int = 15) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    val = ds.rows("validation")
    rows = val[np.linspace(0, len(val) - 1, min(n, len(val))).astype(int)]
    background = ds.rows("train")[:: max(1, len(ds.rows("train")) // 300)]
    if family == "lstm":                          # slower explainer: fewer hours are enough
        rows, background = rows[:: max(1, len(rows) // 150)], background[:: max(1, len(background) // 80)]
    vals, base, X, names = shap_values(model, family, ds, target, rows, background)
    imp = pd.Series(np.abs(vals).mean(axis=0), index=names).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    t = imp.head(top)[::-1]
    ax.barh(t.index, t.values, color=BLUE)
    unit = "probability (log-odds)" if is_classifier(target) else "units of the target"
    ax.set_xlabel(f"mean |SHAP value| ({unit})")
    ax.set_title(f"{label}: what drives the 24 h forecast ({family})")
    fig.tight_layout()
    fig.savefig(out / f"{target}_shap_global.png", dpi=110)
    plt.close(fig)

    # Local: the newest validation hour
    i = len(rows) - 1
    contrib = pd.Series(vals[i], index=names)
    order = contrib.abs().sort_values(ascending=False).index[:12]
    c = contrib[order][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(c.index, c.values, color=[BLUE if v >= 0 else ORANGE for v in c.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"{label}: one forecast explained (issued {rows[i]:%Y-%m-%d %H:%M} UTC)\n"
                 f"base {base:.2f} + contributions = {base + contrib.sum():.2f}")
    ax.set_xlabel("contribution to the forecast")
    fig.tight_layout()
    fig.savefig(out / f"{target}_shap_local.png", dpi=110)
    plt.close(fig)

    summary = {"family": family, "horizon_h": 24, "samples": int(len(rows)),
               "top_features": {k: float(v) for k, v in imp.head(top).items()},
               "local": {"issue_time": str(rows[i]), "base_value": base,
                         "prediction": float(base + contrib.sum()),
                         "contributions": {k: float(contrib[k]) for k in order}}}
    (out / f"{target}_shap.json").write_text(json.dumps(summary, indent=2))
    return summary
