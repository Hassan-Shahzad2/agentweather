import json
import zipfile
import io

import pandas as pd

from src.agents.ledger import MemoryLedger, RecordingLedger
from src.training.registry import Artifact, LocalRegistry
from src.utils import snapshot as SN


def test_models_zip_is_a_working_local_registry(tmp_path):
    arts = {"temp_c": Artifact("temp_c", "ridge", {"temp_c": {"w": 1}}, {"metric": "temp_c", "family": "ridge",
                                                                          "version": 7, "interval": {"level": 0.8}})}
    data = SN.models_zip(arts)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(tmp_path)
    reg = LocalRegistry(tmp_path)
    assert reg.production_version("temp_c") == 7
    assert reg.production("temp_c").models == {"temp_c": {"w": 1}}
    meta = SN.model_meta(arts)
    assert meta["temp_c"]["family"] == "ridge" and meta["temp_c"]["interval"]["level"] == 0.8


def test_merge_features_keeps_newest_rows_and_recent_days():
    idx = pd.date_range("2026-01-01", periods=60 * 24, freq="h", tz="UTC")
    old = pd.DataFrame({"temp_c": 1.0}, index=idx)
    new = pd.DataFrame({"temp_c": 2.0}, index=idx[-5:].append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(hours=1)])))
    m = SN.merge_features(old, new, days=40)
    assert m.index.max() == idx[-1] + pd.Timedelta(hours=1) and (m.loc[idx[-5:], "temp_c"] == 2.0).all()
    assert m.index.min() >= m.index.max() - pd.Timedelta(days=40)


class FakeSession:
    def __init__(self, release_exists=True):
        self.calls, self.headers, self.release_exists = [], {}, release_exists

    def get(self, url, timeout=None):
        self.calls.append(("GET", url))

        class R:
            status_code = 200 if self.release_exists else 404

            def json(s):
                return {"upload_url": "https://uploads.example/assets{?name,label}",
                        "assets": [{"name": "latest.json", "id": 5}]}
        return R()

    def post(self, url, params=None, data=None, json=None, timeout=None, headers=None):
        self.calls.append(("POST", url, (params or {}).get("name")))

        class R:
            def raise_for_status(s):
                pass

            def json(s):
                return {"upload_url": "https://uploads.example/assets{?name}", "assets": []}
        return R()

    def delete(self, url, timeout=None):
        self.calls.append(("DELETE", url))


def test_publish_replaces_assets_and_never_raises():
    s = FakeSession()
    p = SN.Publisher(token="t", session=s)
    assert SN.publish({"latest.json": b"{}", "models.zip": b"z"}, log=lambda *a: None, publisher=p)
    assert ("DELETE", f"{SN.API}/repos/{SN.repo()}/releases/assets/5") in s.calls
    assert [c[2] for c in s.calls if c[0] == "POST"] == ["latest.json", "models.zip"]
    # no token: skipped, not an error
    assert SN.publish({"a": b""}, log=lambda *a: None, publisher=SN.Publisher(token="", session=s)) is False

    class Broken(FakeSession):
        def get(self, url, timeout=None):
            raise ConnectionError("down")
    assert SN.publish({"a": b""}, log=lambda *a: None, publisher=SN.Publisher(token="t", session=Broken())) is False


def test_recording_ledger_survives_a_feature_store_outage():
    class Down(MemoryLedger):
        def write(self, name, rows):
            raise ConnectionError("Hopsworks down")

        def read(self, name, since_ts=None):
            raise ConnectionError("Hopsworks down")

    led = RecordingLedger(Down(), log=lambda *a: None)
    led.write("reports", [{"run_id": "r1", "run_ts": 10, "issue_ts": 9, "headline": "h", "report_text": "t",
                           "llm_model": "m", "used_fallback": 0, "trigger": "daily"}])
    assert led.failures and led.read("reports")["headline"].tolist() == ["h"]
    assert json.loads(json.dumps(led.tables(), default=str))["reports"][0]["run_id"] == "r1"


def test_dashboard_falls_back_to_the_snapshot(monkeypatch):
    from src.dashboard import data as D

    monkeypatch.setattr(D, "load_hopsworks", lambda: (_ for _ in ()).throw(ConnectionError("down")))
    monkeypatch.setattr(SN, "fetch_json", lambda name, session=None: {
        "written_ts": 100, "tables": {"forecasts": [{"run_id": "r", "issue_ts": 1, "target_ts": 2, "horizon_h": 1,
                                                     "metric": "temp_c", "value": 3.0}]}})
    monkeypatch.setattr(SN, "fetch_parquet", lambda name, session=None: pd.DataFrame(
        {"temp_c": [1.0]}, index=pd.DatetimeIndex(["2026-12-01"], tz="UTC")))
    data = D.load_all()
    assert data["_meta"]["source"] == "snapshot" and data["forecasts"]["value"].tolist() == [3.0]
    assert len(data["observed"]) == 1
