import numpy as np
import pandas as pd

from pipelines import train as T
from src.training import evaluate as E
from src.training.registry import LocalRegistry
from tests.test_models import dataset as _dataset


def dataset():
    ds = _dataset()
    idx = ds.frame.index
    ds.frame["hour_local"] = (idx.hour + 5) % 24
    ds.frame["month"] = idx.month
    ds.frame["is_day"] = ((ds.frame["hour_local"] >= 7) & (ds.frame["hour_local"] <= 17)).astype(int)
    return ds


def test_choose_keeps_family_unless_clearly_better():
    # no production model: deploy the best if it beats naive
    assert T.choose("temp_c", "ridge", 1.0, 2.0, None, None)[0] == "ridge"
    assert T.choose("temp_c", "ridge", 3.0, 2.0, None, None)[:2] == (None, "kept")
    # another family 5 % better than production: switch
    fam, verdict, why = T.choose("temp_c", "lstm", 0.95, 2.0, "ridge", 1.0)
    assert (fam, verdict) == ("lstm", "replaced") and "switched" in why
    # best family only 0.5 % better: keep the production family, but refit it (newest data)
    fam, verdict, why = T.choose("temp_c", "lstm", 0.995, 2.0, "ridge", 1.0)
    assert (fam, verdict) == ("ridge", "replaced") and "refit" in why
    # production no longer beats naive and nothing else does: keep as it is
    assert T.choose("temp_c", "lstm", 2.5, 2.0, "ridge", 2.4)[:2] == (None, "kept")


def test_all_labelled_uses_validation_hours_for_fitting():
    ds = dataset()
    full = T.all_labelled(ds)
    assert len(full.rows("train")) == len(ds.rows("train")) + len(ds.rows("validation"))
    assert len(full.rows("validation")) == 0


def test_intervals_come_from_out_of_sample_errors():
    ds = dataset()
    run = E.train_all(ds, ["naive", "ridge"], targets=["temp_c"], log=lambda *a: None)
    iv = T.intervals(ds, run, "ridge", "temp_c", days=8)
    assert iv["level"] == 0.8 and len(iv["lower"]) == len(iv["upper"]) == 24
    assert all(lo <= 0 <= hi for lo, hi in zip(iv["lower"], iv["upper"]))
    assert T.intervals(ds, run, "ridge", "rain_occurred") is None


def test_promote_refits_on_all_data_and_registers(tmp_path, monkeypatch):
    ds = dataset()
    monkeypatch.setattr(E, "METRIC_TARGETS", {"temp_c": ["temp_c"]})
    run = E.train_all(ds, ["naive", "ridge"], targets=["temp_c"], log=lambda *a: None)
    table = E.score(ds, run, "validation")
    best = E.best_per_metric(table)
    reg = LocalRegistry(tmp_path)
    seen = {}

    def fake_refit(ds_, family, targets, log=print):
        models, night, rows = T.refit(ds_, family, targets, log=lambda *a: None)
        seen["rows"] = len(rows)
        return models, night, rows

    d = T.promote(ds, run, table, best, reg, log=lambda *a: None, refit_fn=fake_refit)
    assert d[0]["decision"] == "replaced" and seen["rows"] > len(ds.rows("train"))
    art = reg.production("temp_c")
    assert art.meta["refit_window"][1] > art.meta["train_window"][1]
    assert len(art.meta["interval"]["lower"]) == 24
    # second day, same data: the family is kept and refit again (new version)
    d2 = T.promote(ds, run, table, best, reg, log=lambda *a: None, refit_fn=fake_refit)
    assert d2[0]["version"] == d[0]["version"] + 1 and "refit" in d2[0]["reason"]
    assert np.isfinite(d2[0]["production_score"])
    assert isinstance(art.meta["validation_scores_h24"]["mae"], float)
    assert pd.Timestamp(art.meta["refit_window"][1]) >= ds.rows("validation").max() - pd.Timedelta(hours=1)


def test_lstm_gets_shap_explanations(tmp_path):
    from src.training import models as M
    from src.training.explain import explain

    ds = dataset()
    model = M.make("lstm")
    model.epochs = 2
    model.fit(ds, "temp_c", ds.rows("train"))
    s = explain(model, "lstm", ds, "temp_c", "Temperature", tmp_path, n=60)
    assert (tmp_path / "temp_c_shap_global.png").exists() and (tmp_path / "temp_c_shap_local.png").exists()
    assert s["family"] == "lstm" and any("last 72 h" in k for k in s["top_features"])
