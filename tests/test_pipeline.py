"""End-to-end pipeline tests with fake sources and the in-memory store (no internet, no keys)."""

import numpy as np
import pandas as pd
import pytest

import pipelines.feature_pipeline as fp
from src.features.store import MemoryStore

NOW = pd.Timestamp.now(tz="UTC").floor("h")


def fake_sources(with_aqicn=True, temp_shift=0.0):
    hours = pd.date_range(NOW - pd.Timedelta(hours=80), NOW, freq="h")
    fetched = NOW + pd.Timedelta(minutes=7)
    n = len(hours)
    weather = pd.DataFrame({"source": "open_meteo_weather_hist", "observed_at": hours, "fetched_at": fetched,
                            "temp_c": 20 + np.sin(np.arange(n)) + temp_shift, "humidity_pct": 60.0,
                            "precip_mm": 0.0, "uv_index": 1.0, "wind_speed_ms": 2.0, "wind_dir_deg": 180.0})
    air = pd.DataFrame({"source": "open_meteo_air", "observed_at": hours, "fetched_at": fetched,
                        "aqi_us": 150.0, "pm2_5": 60.0, "pm10": 80.0})
    frames = [weather, air]
    if with_aqicn:
        frames.append(pd.DataFrame({"source": ["aqicn"], "observed_at": [NOW - pd.Timedelta(hours=14)],
                                    "fetched_at": [fetched], "aqicn_aqi": [161.0], "aqicn_dominant": ["pm25"]}))
    return frames


def run_with(monkeypatch, store, **kw):
    frames = fake_sources(**kw)
    monkeypatch.setattr(fp, "fetch_raw", lambda *a, **k: frames)
    return fp.run(store)


def test_one_row_per_hour_and_rerun_is_identical(monkeypatch):
    s = MemoryStore()
    a = run_with(monkeypatch, s)
    b = run_with(monkeypatch, s)
    assert len(s.features) == fp.DEFAULT_HOURS and not s.features.duplicated(["city", "ts"]).any()
    same = lambda r: r.drop(columns="computed_ts").reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(same(a), same(b))


def test_schema_is_fixed_even_when_a_source_is_down(monkeypatch):
    rows = run_with(monkeypatch, MemoryStore(), with_aqicn=False)
    assert list(rows.columns) == ["city", "ts", "time", "computed_ts"] + fp.feature_columns()


def test_snapshot_survives_from_the_store_when_the_source_is_down_later(monkeypatch):
    s = MemoryStore()
    first = run_with(monkeypatch, s, with_aqicn=True)
    again = run_with(monkeypatch, s, with_aqicn=False)   # AQICN down on the re-run
    hour = NOW - pd.Timedelta(hours=14)
    pick = lambda r: r.loc[r["time"] == hour, "aqicn_aqi"].iloc[0]  # noqa: E731
    assert pick(first) == 161.0 and pick(again) == 161.0


def test_refetchable_values_are_updated_on_rerun(monkeypatch):
    s = MemoryStore()
    run_with(monkeypatch, s, temp_shift=0.0)
    run_with(monkeypatch, s, temp_shift=1.0)              # the source revised its values
    last = s.features.sort_values("ts").iloc[-1]
    assert np.isclose(last["temp_c"], 21 + np.sin(80))


def test_failure_gives_exit_code_1(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Open-Meteo down")
    monkeypatch.setattr(fp, "fetch_raw", boom)
    monkeypatch.setattr(fp, "HopsworksStore", lambda **k: MemoryStore())
    assert fp.main([]) == 1


def test_daily_limit_skips_cleanly_and_tells_the_agents_job(monkeypatch, tmp_path):
    from src.ingestion.http import DailyLimitError

    def limit(*a, **k):
        raise DailyLimitError("Open-Meteo daily request limit reached")
    s = MemoryStore()
    monkeypatch.setattr(fp, "fetch_raw", limit)
    monkeypatch.setattr(fp, "HopsworksStore", lambda **k: s)
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert fp.main([]) == 0                               # green run, nothing lost
    assert out.read_text() == "skipped=true\n"
    assert s.features.empty if hasattr(s.features, "empty") else not s.features


def test_start_after_end_is_rejected():
    with pytest.raises(ValueError):
        fp.run(MemoryStore(), start=NOW, end=NOW - pd.Timedelta(hours=2))


def test_targets_are_written_and_match_the_feature_row_24_hours_later(monkeypatch):
    s = MemoryStore()
    run_with(monkeypatch, s)
    t, f = s.targets, s.features.set_index("ts")
    assert len(t) == fp.DEFAULT_HOURS and not t.duplicated(["city", "ts"]).any()
    # The label hours of these targets are the 24 processed hours.
    assert (t["ts"] + 24 * 3600).tolist() == sorted(f.index)
    row = t.iloc[0]
    assert np.isclose(row["target_temp_c"], f.loc[row["ts"] + 24 * 3600, "temp_c"])


def test_dry_run_writes_nothing(monkeypatch):
    s = MemoryStore()
    monkeypatch.setattr(fp, "fetch_raw", lambda *a, **k: fake_sources())
    fp.run(s, dry_run=True)
    assert s.features.empty and s.raw.empty and s.targets.empty
