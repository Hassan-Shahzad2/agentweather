import numpy as np
import pandas as pd

import pipelines.backfill as bf
import pipelines.feature_pipeline as fp
from src.features.store import MemoryStore

START = pd.Timestamp("2026-10-30 00:00", tz="UTC")
END = pd.Timestamp("2026-12-02 05:00", tz="UTC")


def fake_fetch(warm, end, keyed=True):
    hours = pd.date_range(warm, end, freq="h")
    n = np.arange(len(hours))
    stamp = end + pd.Timedelta(minutes=7)
    weather = pd.DataFrame({"source": "open_meteo_weather_hist", "observed_at": hours, "fetched_at": stamp,
                            "temp_c": 20 + np.sin(n / 5), "humidity_pct": 60.0, "precip_mm": 0.0,
                            "uv_index": 1.0, "wind_speed_ms": 2.0, "wind_dir_deg": 180.0})
    air = pd.DataFrame({"source": "open_meteo_air", "observed_at": hours, "fetched_at": stamp,
                        "aqi_us": 150 + 10 * np.cos(n / 7)})
    return [weather, air]


def test_months_cover_the_window_without_gaps():
    pieces = bf.months(START, END)
    assert [p[0].month for p in pieces] == [10, 11, 12]
    assert sum(bf.hours_in(a, b) for a, b in pieces) == bf.hours_in(START, END)
    for (a1, b1), (a2, _) in zip(pieces, pieces[1:]):
        assert a2 - b1 == pd.Timedelta(hours=1)


def test_backfill_writes_every_hour_once_and_resumes(monkeypatch):
    monkeypatch.setattr(fp, "fetch_raw", fake_fetch)
    s = MemoryStore()
    stats = bf.run_backfill(s, START, END, batch_months=2)
    assert stats["written_hours"] == bf.hours_in(START, END)
    assert len(s.features) == bf.hours_in(START, END) and not s.features["ts"].duplicated().any()
    again = bf.run_backfill(s, START, END, batch_months=2)          # everything already there
    assert again["written_hours"] == 0 and again["skipped_hours"] == bf.hours_in(START, END)


def test_targets_are_continuous_across_month_and_batch_borders(monkeypatch):
    monkeypatch.setattr(fp, "fetch_raw", fake_fetch)
    s = MemoryStore()
    bf.run_backfill(s, START, END, batch_months=1)
    t = s.targets.sort_values("ts")
    assert not t["ts"].duplicated().any()
    assert (t["ts"].diff().dropna() == 3600).all()                    # no missing issue hour
    assert bf.check(s, START, END)


def test_each_batch_is_downloaded_once(monkeypatch):
    calls = []

    def counting_fetch(warm, end, keyed=True):
        calls.append((warm, end))
        return fake_fetch(warm, end, keyed)

    monkeypatch.setattr(fp, "fetch_raw", counting_fetch)
    bf.run_backfill(MemoryStore(), START, END, batch_months=2)     # 3 months -> 2 batches
    assert len(calls) == 2


def test_backfill_creates_training_view_but_dry_run_does_not(monkeypatch):
    monkeypatch.setattr(fp, "fetch_raw", fake_fetch)
    calls = []

    class Spy(MemoryStore):
        def ensure_training_view(self, labels, extras):
            calls.append((labels, extras))

    bf.run_backfill(Spy(), START, END, batch_months=2, dry_run=True)
    assert calls == []
    bf.run_backfill(Spy(), START, END, batch_months=2)
    labels, extras = calls[0]
    assert "target_aqi_us" in labels and "target_time" in extras


def test_batch_with_features_but_no_targets_is_redone(monkeypatch):
    monkeypatch.setattr(fp, "fetch_raw", fake_fetch)
    s = MemoryStore()
    bf.run_backfill(s, START, END, batch_months=2)
    s.targets = s.targets.iloc[0:0]                      # as if the targets write had failed
    assert not bf.check(s, START, END)
    again = bf.run_backfill(s, START, END, batch_months=2)
    assert again["written_hours"] == bf.hours_in(START, END)
    assert bf.check(s, START, END)
