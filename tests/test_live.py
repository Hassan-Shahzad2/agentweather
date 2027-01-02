import pandas as pd

from src.dashboard import live as L
from src.utils import snapshot as SN
from tests.test_agents import features, registry  # noqa: F401 - pytest fixture


def test_live_run_forecasts_and_writes_nothing(registry, monkeypatch):  # noqa: F811
    import pipelines.feature_pipeline as fp

    hist = features()
    fresh = hist.iloc[-24:].copy()
    fresh["ts"] = ((fresh.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
    monkeypatch.setattr(fp, "run", lambda store, keyed=True: fresh.reset_index(drop=True))
    monkeypatch.setattr(SN, "fetch_parquet", lambda name, session=None: hist.iloc[:-24])
    monkeypatch.setattr(SN, "fetch_models", lambda dest, session=None: registry.root)
    res = L.run_live(log=lambda *a: None)
    assert len(res["forecasts"]) == 8 * 24 and res["final"]["report_written"]
    assert res["observed"].index.max() == hist.index.max()
    assert isinstance(res["reports"], pd.DataFrame) and len(res["reports"]) == 1


def test_live_run_still_forecasts_when_the_fetch_fails(registry, monkeypatch):  # noqa: F811
    import pipelines.feature_pipeline as fp

    def down(store, keyed=True):
        raise RuntimeError("daily limit")
    monkeypatch.setattr(fp, "run", down)
    monkeypatch.setattr(SN, "fetch_parquet", lambda name, session=None: features())
    monkeypatch.setattr(SN, "fetch_models", lambda dest, session=None: registry.root)
    res = L.run_live(log=lambda *a: None)
    assert res["fetch_error"] and len(res["forecasts"]) == 8 * 24
