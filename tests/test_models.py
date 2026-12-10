import numpy as np
import pandas as pd
import pytest

from src.training import data as D
from src.training import models as M

N = 24 * 40


def dataset():
    idx = pd.date_range("2024-01-01", periods=N, freq="h", tz="UTC")
    n = np.arange(N)
    rng = np.random.default_rng(0)
    f = pd.DataFrame(index=idx)
    f["temp_c"] = 20 + 5 * np.sin(2 * np.pi * n / 24) + rng.normal(0, 0.3, N)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * n / 24), np.cos(2 * np.pi * n / 24)
    f["temp_c_imputed"] = 0
    split = pd.Series("train", index=idx)
    split.iloc[-24 * 10:] = "validation"
    labels = {"temp_c": pd.DataFrame({h: f["temp_c"].shift(-h) for h in D.HORIZONS}, index=idx)}
    usable = {"temp_c": labels["temp_c"].notna()}
    return D.Dataset(f, ["temp_c", "hour_sin", "hour_cos"], labels, usable, split)


@pytest.mark.parametrize("name", ["naive", "climatology", "ridge", "gbm", "sarimax"])
def test_models_learn_a_daily_cycle(name):
    ds = dataset()
    train, val = ds.rows("train"), ds.rows("validation")[:-24]
    m = M.make(name).fit(ds, "temp_c", train)
    p = m.predict(ds, "temp_c", val)
    assert p.shape == (len(val), 24)
    err = np.sqrt(np.nanmean((p - ds.labels["temp_c"].loc[val].to_numpy()) ** 2))
    assert err < 1.0, f"{name}: rmse {err:.2f}"


def test_naive_is_the_value_24_hours_before_the_target():
    ds = dataset()
    rows = ds.rows("validation")[:5]
    p = M.Naive().predict(ds, "temp_c", rows)
    assert np.allclose(p[:, -1], ds.frame.loc[rows, "temp_c"])                 # h = 24: value now
    assert np.allclose(p[:, 0], ds.frame["temp_c"].shift(23).loc[rows])         # h = 1: t - 23 h


def test_fast_sarimax_matches_statsmodels_forecast():
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ds = dataset()
    m = M.Sarimax(fit_days=20).fit(ds, "temp_c", ds.rows("train"))
    t = ds.rows("validation")[30]
    ours = m.predict(ds, "temp_c", pd.DatetimeIndex([t]))[0]
    y = m._series(ds, "temp_c")
    start = y.index.get_indexer([t])[0] - 24 * 30
    seg = y.iloc[start:y.index.get_loc(t) + 1] - m.mean
    ref = SARIMAX(seg.to_numpy(), order=m.order, seasonal_order=m.seasonal, trend="n").filter(m.params)
    assert np.allclose(ours, ref.forecast(24) + m.mean, atol=1e-6)


def test_lstm_learns_and_survives_pickling():
    pytest.importorskip("torch")
    import pickle

    ds = dataset()
    train, val = ds.rows("train"), ds.rows("validation")[:-24]
    m = M.make("lstm")
    m.epochs, m.window, m.stride = 15, 48, 1
    m.fit(ds, "temp_c", train)
    p = m.predict(ds, "temp_c", val)
    err = np.sqrt(np.nanmean((p - ds.labels["temp_c"].loc[val].to_numpy()) ** 2))
    assert err < 2.0, err
    again = pickle.loads(pickle.dumps(m)).predict(ds, "temp_c", val)
    assert np.allclose(p, again, atol=1e-5)


def test_sarimax_falls_back_when_the_fit_fails(monkeypatch):
    """A linear-algebra error in the full seasonal fit must not lose the family."""
    from statsmodels.tsa.statespace.mlemodel import MLEModel

    original, calls = MLEModel.fit, []

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("LU decomposition error.")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MLEModel, "fit", flaky)
    test_models_learn_a_daily_cycle("sarimax")
    assert len(calls) == 2
