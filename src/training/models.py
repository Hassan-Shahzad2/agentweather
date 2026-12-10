"""The model families. Every model forecasts one target for all horizons (t + 1 ... t + 24 h)
from issue hour t, through the same small interface:

    m.fit(ds, target, rows)          rows: issue hours to learn from (training split)
    m.predict(ds, target, rows)      -> array (len(rows), len(HORIZONS))

Families (brief: statistical, classical ML, deep learning, plus the naive baseline):
    naive        value 24 h before the target hour (the brief's baseline)
    climatology  mean of the target hour's (hour of day, month) in training
    sarimax      SARIMAX(1,0,1)(1,0,1,24), statistical
    ridge        Ridge regression (logistic regression for rain), classical ML
    gbm          histogram gradient boosting, horizon as an input, classical ML
    lstm         LSTM on the last 72 hours, deep learning (src/training/lstm.py)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training.data import CLASSIFICATION, HORIZONS, Dataset

SEED = 42


def is_classifier(target: str) -> bool:
    return target in CLASSIFICATION


def _usable_rows(ds: Dataset, target: str, rows: pd.Index, h: int | None = None) -> pd.Index:
    ok = ds.usable[target].loc[rows]
    keep = ok[h] if h is not None else ok.any(axis=1)
    return rows[keep.to_numpy()]


class Naive:
    """Forecast for t + h = observed value at t + h - 24 h (always known at issue time)."""
    name, family = "naive", "baseline"

    def fit(self, ds, target, rows):
        return self

    def predict(self, ds, target, rows):
        y = ds.frame[target]
        return np.column_stack([y.shift(24 - h).reindex(rows).to_numpy() for h in HORIZONS])


class Climatology:
    """Training mean for each (hour of day, month) of the target hour."""
    name, family = "climatology", "baseline"

    def fit(self, ds, target, rows):
        y = ds.frame.loc[rows, target]
        idx = y.index
        self.table = y.groupby([idx.hour, idx.month]).mean()
        self.by_hour = y.groupby(idx.hour).mean()          # fallback for a month never seen
        self.overall = float(y.mean())
        return self

    def predict(self, ds, target, rows):
        rows = pd.DatetimeIndex(rows)
        out = np.empty((len(rows), len(HORIZONS)))
        for j, h in enumerate(HORIZONS):
            t = rows + pd.Timedelta(hours=h)
            keys = pd.MultiIndex.from_arrays([t.hour, t.month])
            hourly = self.by_hour.reindex(t.hour).fillna(self.overall).to_numpy()
            out[:, j] = self.table.reindex(keys).fillna(pd.Series(hourly, index=keys)).to_numpy()
        return out


def _matrix(ds: Dataset, rows, features: list[str]) -> np.ndarray:
    """Inputs in the column order the model was trained with (a column the frame no longer
    has becomes missing, so an older registered model still runs)."""
    return ds.frame.reindex(index=rows, columns=features).to_numpy(dtype=float)


class Ridge:
    """Ridge with one coefficient set per horizon (multi-output); logistic regression for rain.
    Missing inputs: training median; inputs scaled with training mean and std."""
    name, family = "ridge", "classical_ml"

    def __init__(self, alphas=(0.1, 1.0, 10.0, 100.0)):
        self.alphas = alphas

    def _prep(self, X, fit=False):
        if fit:
            self.median = np.nanmedian(X, axis=0)
            self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        X = np.where(np.isfinite(X), X, self.median)
        if fit:
            self.mean, self.std = X.mean(axis=0), X.std(axis=0)
            self.std[self.std == 0] = 1.0
        return (X - self.mean) / self.std

    def fit(self, ds, target, rows):
        from sklearn.linear_model import LogisticRegression
        from sklearn.linear_model import Ridge as SkRidge

        rows = _usable_rows(ds, target, rows)
        self.features = list(ds.features)
        X = self._prep(_matrix(ds, rows, self.features), fit=True)
        Y = ds.labels[target].loc[rows].to_numpy(dtype=float)
        ok = ds.usable[target].loc[rows].to_numpy()
        if is_classifier(target):
            self.models = []
            for j in range(Y.shape[1]):
                m = ok[:, j]
                self.models.append(LogisticRegression(C=0.1, max_iter=500).fit(X[m], Y[m, j]))
            return self
        Y = np.where(ok, Y, np.nanmean(Y, axis=0))           # a handful of unusable labels
        cut = int(len(X) * 0.8)                              # time-ordered inner check for alpha
        scores = {}
        for a in self.alphas:
            p = SkRidge(alpha=a).fit(X[:cut], Y[:cut]).predict(X[cut:])
            scores[a] = float(np.sqrt(((p - Y[cut:]) ** 2).mean()))
        self.alpha = min(scores, key=scores.get)
        self.model = SkRidge(alpha=self.alpha).fit(X, Y)
        return self

    def predict(self, ds, target, rows):
        X = self._prep(_matrix(ds, rows, self.features))
        if is_classifier(target):
            return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
        return self.model.predict(X)

    def explain_model(self, target, h=24):
        """(model, transformed-input function) for SHAP at one horizon."""
        if is_classifier(target):
            return self.models[HORIZONS.index(h)], self._prep
        from sklearn.linear_model import Ridge as SkRidge

        j = HORIZONS.index(h)
        single = SkRidge(alpha=self.alpha)
        single.coef_, single.intercept_ = self.model.coef_[j], self.model.intercept_[j]
        single.n_features_in_ = self.model.n_features_in_
        return single, self._prep


class GBM:
    """Histogram gradient boosting, ONE model for all horizons: each training row is
    (features at t, horizon h, hour of the target time t + h). Rows are subsampled
    (every `stride`-th issue hour) to keep the daily run fast."""
    name, family = "gbm", "classical_ml"

    def __init__(self, stride: int = 3, max_iter: int = 300):
        self.stride, self.max_iter = stride, max_iter

    @staticmethod
    def _stack(X, rows, horizons):
        rows = pd.DatetimeIndex(rows)
        blocks = []
        for h in horizons:
            th = rows + pd.Timedelta(hours=h)
            local = (th.hour + 5) % 24                       # Lahore local hour of the target
            extra = np.column_stack([np.full(len(rows), h), np.sin(2 * np.pi * local / 24),
                                     np.cos(2 * np.pi * local / 24)])
            blocks.append(np.hstack([X, extra]))
        return np.vstack(blocks)

    def fit(self, ds, target, rows):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        rows = _usable_rows(ds, target, rows)[:: self.stride]
        self.features = list(ds.features)
        X = _matrix(ds, rows, self.features)
        Y = ds.labels[target].loc[rows].to_numpy(dtype=float)
        ok = ds.usable[target].loc[rows].to_numpy()
        Xs = self._stack(X, rows, HORIZONS)
        ys, ms = Y.T.reshape(-1), ok.T.reshape(-1)
        kw = dict(max_iter=self.max_iter, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=20, random_state=SEED)
        cls = HistGradientBoostingClassifier if is_classifier(target) else HistGradientBoostingRegressor
        self.model = cls(**kw).fit(Xs[ms], ys[ms])
        self.feature_names = list(ds.features) + ["horizon_h", "target_hour_sin", "target_hour_cos"]
        return self

    def predict(self, ds, target, rows):
        Xs = self._stack(_matrix(ds, rows, self.features), rows, HORIZONS)
        p = (self.model.predict_proba(Xs)[:, 1] if is_classifier(target) else self.model.predict(Xs))
        return p.reshape(len(HORIZONS), len(rows)).T

    def explain_input(self, ds, rows, h=24):
        return self._stack(_matrix(ds, rows, self.features), rows, [h])


class Sarimax:
    """SARIMAX(1,0,1)(1,0,1,24) with a constant, fitted on the last `fit_days` of training
    (long hourly series are slow to fit). Forecasts from EVERY issue hour use the fitted
    parameters: the Kalman filter runs once over all hours, then each state is projected
    1 ... 24 steps ahead with the model's matrices. This gives exactly the forecast that
    statsmodels would give from each origin, in seconds instead of hours."""
    name, family = "sarimax", "statistical"

    def __init__(self, fit_days: int = 90, order=(1, 0, 1), seasonal=(1, 0, 1, 24)):
        self.fit_days, self.order, self.seasonal = fit_days, order, seasonal

    def _series(self, ds, target):
        return ds.frame[target].astype(float).interpolate(limit_direction="both")

    def fit(self, ds, target, rows):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = self._series(ds, target).loc[:rows.max()].iloc[-self.fit_days * 24:]
        self.mean = float(y.mean())
        # Very regular series can make the default start values non-stationary, and the fit
        # then fails with a linear-algebra error (seen on GitHub Actions). Fall back to a
        # simpler seasonal part rather than losing the whole family; `self.seasonal` records
        # which model was used, so predict() rebuilds the same one.
        attempts = [self.seasonal, (1, 0, 0, self.seasonal[3]), (0, 0, 0, 0)]
        for seasonal in attempts:
            try:
                mod = SARIMAX((y - self.mean).to_numpy(), order=self.order, seasonal_order=seasonal,
                              trend="n", enforce_stationarity=True, enforce_invertibility=True)
                self.params = mod.fit(disp=False, maxiter=200).params
                self.seasonal = seasonal
                return self
            except (np.linalg.LinAlgError, ValueError) as e:
                error = e
        raise error

    def predict(self, ds, target, rows):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = self._series(ds, target)
        end = y.index.get_indexer([pd.Timestamp(rows.max())])[0]
        start = max(0, y.index.get_indexer([pd.Timestamp(rows.min())])[0] - 24 * 30)  # filter warm-up
        seg = y.iloc[start:end + 1] - self.mean
        mod = SARIMAX(seg.to_numpy(), order=self.order, seasonal_order=self.seasonal, trend="n")
        res = mod.filter(self.params)
        a = res.filtered_state                                # (k_states, n): state given data up to t
        fr = res.filter_results                               # matrices with the fitted parameters
        T = fr.transition[:, :, 0]
        Z = fr.design[:, :, 0]
        out = np.empty((len(HORIZONS), a.shape[1]))
        P = np.eye(T.shape[0])
        for j, h in enumerate(HORIZONS):
            P = T @ P if j else np.linalg.matrix_power(T, h)
            out[j] = (Z @ P @ a)[0]
        pos = seg.index.get_indexer(pd.DatetimeIndex(rows))
        return out[:, pos].T + self.mean


def make(name: str):
    from src.training.lstm import LSTM

    return {"naive": Naive, "climatology": Climatology, "ridge": Ridge, "gbm": GBM,
            "sarimax": Sarimax, "lstm": LSTM}[name]()
