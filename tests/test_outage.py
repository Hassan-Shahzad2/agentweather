"""Running on the backup while Hopsworks is down, and switching back afterwards."""

import pandas as pd

from pipelines import feature_pipeline as FP
from pipelines import run_agents as RA
from src.agents.ledger import MemoryLedger, RecordingLedger
from src.dashboard import data as D
from src.utils import snapshot as SN


def test_status_records_the_outage_and_its_end():
    s = SN.status_after({}, "backup", 100)
    assert s["active_source"] == "backup" and s["outage_since"] == 100
    s = SN.status_after(s, "backup", 200)                 # still down: start time kept
    assert s["outage_since"] == 100 and s["changed_ts"] == 100
    s = SN.status_after(s, "hopsworks", 300)
    assert s["active_source"] == "hopsworks" and s["outage_since"] is None
    assert s["last_outage"] == {"since": 100, "until": 300}


def test_pending_rows_add_up():
    p = SN.add_pending({"forecasts": [{"a": 1}]}, {"forecasts": [{"a": 2}], "alerts": [{"b": 1}]})
    assert p == {"forecasts": [{"a": 1}, {"a": 2}], "alerts": [{"b": 1}]}


def test_feature_run_catches_up_after_an_outage(monkeypatch):
    published, runs = [], []
    since = int(pd.Timestamp("2026-12-31 03:20", tz="UTC").timestamp())
    monkeypatch.setattr(SN, "read_status", lambda: {"active_source": "backup", "outage_since": since})
    monkeypatch.setattr(SN, "publish", lambda files, log=print: published.append(files) or True)
    monkeypatch.setattr(FP, "run", lambda store, start=None, end=None, keyed=True: runs.append(start))
    FP.sync_after_outage(object(), now=since + 7200)
    assert runs == [pd.Timestamp("2026-12-31 03:00", tz="UTC")]
    import json
    status = json.loads(published[0][SN.STATUS])
    assert status["active_source"] == "hopsworks" and status["last_outage"]["since"] == since


def test_failed_catch_up_keeps_the_outage(monkeypatch):
    published = []
    monkeypatch.setattr(SN, "read_status", lambda: {"active_source": "backup", "outage_since": 100})

    def boom(*a, **k):
        raise OSError("still down")
    monkeypatch.setattr(SN, "publish", lambda files, log=print: published.append(files) or True)
    monkeypatch.setattr(FP, "run", boom)
    FP.sync_after_outage(object(), now=500)
    assert published == []                                 # status stays "backup", retried next run


def test_no_status_write_when_nothing_changed(monkeypatch):
    published = []
    monkeypatch.setattr(SN, "read_status", lambda: {"active_source": "hopsworks", "outage_since": None})
    monkeypatch.setattr(SN, "publish", lambda files, log=print: published.append(files) or True)
    FP.sync_after_outage(object(), now=500)
    assert published == []


def test_agent_rows_wait_and_are_written_later(monkeypatch):
    store = {}
    monkeypatch.setattr(SN, "fetch_json", lambda name: store[name] if name in store else (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(SN, "publish", lambda files, log=print: store.update(
        {k: __import__("json").loads(v) for k, v in files.items()}) or True)
    rec = RecordingLedger(MemoryLedger())
    rec.write("reports", [{"run_id": "r1", "run_ts": 1, "headline": "Smog again"}])
    RA.keep_pending(rec, log=lambda *a: None)
    assert len(store[SN.PENDING]["reports"]) == 1
    target = MemoryLedger()
    RA.sync_pending(target, log=lambda *a: None)
    assert target.read("reports")["headline"].tolist() == ["Smog again"]
    assert store[SN.PENDING] == {}


def test_dashboard_follows_the_pipeline_onto_the_backup(monkeypatch):
    monkeypatch.setattr(D, "source", lambda: "hopsworks")
    monkeypatch.setattr(SN, "read_status", lambda: {"active_source": "backup", "outage_since": 1})
    monkeypatch.setattr(D, "load_hopsworks", lambda: (_ for _ in ()).throw(AssertionError("not used")))
    monkeypatch.setattr(D, "load_snapshot", lambda: {"agent_state": pd.DataFrame({"run_ts": [10, 30]}),
                                                     "_meta": {"source": "snapshot", "snapshot_ts": 30}})
    data = D.load_all()
    assert data["_meta"]["source"] == "snapshot" and data["_meta"]["last_updated"] == 30
