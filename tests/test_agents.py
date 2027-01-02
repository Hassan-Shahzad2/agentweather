"""Agent layer: LLM fallbacks, alert rules, ledger, the whole graph (no network, no keys)."""

import json

import numpy as np
import pandas as pd
import pytest
import requests

from src.agents import alerts as A
from src.agents import forecast as F
from src.agents import graph as G
from src.agents import llm
from src.agents import report as R
from src.agents.ledger import MemoryLedger, prepare
from src.training import models as M
from src.training.registry import Artifact, LocalRegistry

CHAIN = [("openai", "gpt-test"), ("groq", "fallback-test")]


def no_sleep(_):
    pass


def test_llm_falls_back_to_second_model_then_template():
    calls = []

    def post(provider, model, *a):
        calls.append(provider)
        if provider == "openai":
            raise requests.Timeout("slow")
        return '{"ok": "yes"}'

    result, parsed = llm.call("alert", "r1", "p", "s", llm.parse_json, post=post, sleep=no_sleep, chain=CHAIN)
    assert parsed == {"ok": "yes"} and result.used_fallback and result.model == "fallback-test"
    assert calls == ["openai"] * 3 + ["groq"]                   # 3 attempts with backoff, then fallback
    assert [c["status"] for c in result.calls] == ["timeout"] * 3 + ["ok"]

    def broken(*a):
        raise RuntimeError("HTTP 401: invalid key")
    result, parsed = llm.call("alert", "r1", "p", "s", None, post=broken, sleep=no_sleep, chain=CHAIN)
    assert parsed is None and result.model == "template"
    assert result.calls[-1]["status"] == "fallback" and len(result.calls) == 7


def test_llm_answer_that_fails_validation_is_logged_as_invalid():
    result, parsed = llm.call("alert", "r1", "p", "s", llm.parse_json, post=lambda *a: "no json here",
                              sleep=no_sleep, chain=CHAIN[:1])
    assert parsed is None and result.calls[0]["status"] == "invalid"


def table(**cols):
    idx = pd.date_range("2026-12-10 01:00", periods=24, freq="h", tz="UTC")
    t = pd.DataFrame({k: np.full(24, v, float) for k, v in cols.items()}, index=idx)
    if {"temp_c", "humidity_pct"} <= set(t):
        t["heat_index_c"] = F.heat_index_c(t["temp_c"], t["humidity_pct"])
    return t


def test_rules_keep_the_highest_level_per_hazard():
    hits = A.evaluate(table(aqi_us=250, temp_c=20, humidity_pct=50, uv_index=2, wind_speed_ms=2,
                            precip_mm=0, rain_occurred=0.1))
    assert [h["id"] for h in hits] == ["aqi_very_unhealthy"]
    calm = A.evaluate(table(aqi_us=60, temp_c=20, humidity_pct=50, uv_index=2, wind_speed_ms=2,
                            precip_mm=0, rain_occurred=0.1))
    assert calm == []
    cold = A.evaluate(table(aqi_us=60, temp_c=1, humidity_pct=50))
    assert [h["id"] for h in cold] == ["frost"]


def test_heat_index_matches_noaa_chart():
    hi = F.heat_index_c(np.array([35.0, 30.0]), np.array([60.0, 70.0]))
    assert abs(hi.iloc[0] - 45.3) < 0.5 and abs(hi.iloc[1] - 35.0) < 0.5   # 95 °F/60 % -> 114 °F


def test_alert_advice_with_numbers_is_rejected_and_numbers_come_from_code():
    hits = A.evaluate(table(aqi_us=320))
    check = A.validator(hits)
    good = {h["id"]: {a: "Stay indoors." for a in A.AUDIENCES} for h in hits}
    assert check(json.dumps(good))
    bad = {h["id"]: {a: "AQI will be 999, stay indoors." for a in A.AUDIENCES} for h in hits}
    with pytest.raises(ValueError):
        check(json.dumps(bad))

    def fake(agent, run_id, prompt, system, validate):
        return llm.LLMResult("x", "fake", False, []), validate(json.dumps(good))
    rows, hits, new, _ = A.run(table(aqi_us=320), None, "r", 0, 0, call=fake)
    assert new and len(rows) == 3 and {r["audience"] for r in rows} == set(A.AUDIENCES)
    assert all("320" in r["message"] and "Stay indoors." in r["message"] for r in rows)
    _, _, again, _ = A.run(table(aqi_us=320), {"active_alerts": ["aqi_hazardous"]}, "r2", 0, 0, call=fake)
    assert not again                                             # same alert as last run: not new


def test_no_alert_is_logged_too():
    rows, hits, new, calls = A.run(table(aqi_us=40, temp_c=20), None, "r", 0, 0)
    assert len(rows) == 1 and rows[0]["rule"] == "none" and not new and calls == []


def test_report_template_has_every_section():
    f = R.facts(table(aqi_us=180, temp_c=20, humidity_pct=50, rain_occurred=0.3, precip_mm=0.1,
                      uv_index=4, wind_speed_ms=3, wind_dir=300))
    tab = table(aqi_us=180, temp_c=20, humidity_pct=50, rain_occurred=0.3, precip_mm=0.1,
                uv_index=4, wind_speed_ms=3, wind_dir=300)
    text = R.render(R.template(f, [], tab, R.story(tab)), f, [], "template", tab.index[0])
    for word in ("The day ahead", "The air", "What to do", "Forecast at a glance", "Morning", "°C"):
        assert word in text
    assert "unhealthy" in text and "NW" in text and "weather report" not in text.split("\n")[0].lower()


def test_ledger_schema_is_fixed_and_upserts():
    led = MemoryLedger()
    led.write("forecasts", [{"run_id": "a", "issue_ts": 1, "target_ts": 2, "horizon_h": 1, "metric": "temp_c",
                             "value": 1.0}])
    led.write("forecasts", [{"run_id": "b", "issue_ts": 1, "target_ts": 2, "horizon_h": 1, "metric": "temp_c",
                             "value": 2.0}])
    df = led.read("forecasts")
    assert len(df) == 1 and df["value"].iloc[0] == 2.0 and df["model_version"].iloc[0] == -1
    with pytest.raises(ValueError):
        prepare("forecasts", [{"run_id": "a", "surprise": 1}])


def features(hours=24 * 40):
    idx = pd.date_range("2026-11-01", periods=hours, freq="h", tz="UTC")
    n = np.arange(hours)
    f = pd.DataFrame(index=idx)
    for col, base in {"aqi_us": 150, "temp_c": 18, "precip_mm": 0, "humidity_pct": 60, "uv_index": 2,
                      "wind_speed_ms": 2, "rain_occurred": 0}.items():
        f[col] = base + (np.sin(2 * np.pi * n / 24) if col in ("temp_c", "aqi_us") else 0)
    f["wind_dir_sin"], f["wind_dir_cos"] = 0.0, -1.0                      # from the south
    return f


@pytest.fixture
def registry(tmp_path):
    reg = LocalRegistry(tmp_path)
    ds = F.live_dataset(features(), [])
    rows = []
    for metric, targets in {"aqi_us": ["aqi_us"], "temp_c": ["temp_c"], "precip_mm": ["precip_mm"],
                            "rain_occurred": ["rain_occurred"], "humidity_pct": ["humidity_pct"],
                            "uv_index": ["uv_index"], "wind_speed_ms": ["wind_speed_ms"],
                            "wind_dir": ["wind_dir_sin", "wind_dir_cos"]}.items():
        models = {t: M.make("naive").fit(ds, t, ds.frame.index) for t in targets}
        v = reg.register(Artifact(metric, "naive", models, {"metric": metric, "family": "naive", "features": [],
                                                            "validation_scores_h24": {"mae": 1.0}}))
        rows.append({"metric": metric, "version": v, "decision": "replaced", "decided_ts": 1})
    reg.log_decisions(rows)
    return reg


def test_graph_runs_end_to_end_and_saves_state(registry):
    led = MemoryLedger()

    def fake_llm(agent, run_id, prompt, system, validate):
        return llm.LLMResult(None, "template", True, [{"call_id": agent, "run_id": run_id, "agent": agent,
                                                       "status": "fallback"}]), None
    ctx = G.Context(ledger=led, registry=registry, features=features(), call=fake_llm, dry_run=True, log=lambda *a: None)
    final = G.run(ctx)
    assert final["status"] == "ok" and final["run_type"] == "daily" and final["report_written"]
    assert len(led.read("forecasts")) == 8 * 24
    assert set(led.read("forecasts")["metric"]) >= {"aqi_us", "wind_dir"}
    assert abs(led.read("forecasts").query("metric == 'wind_dir'")["value"].iloc[0] - 180) < 1e-6
    assert len(led.read("agent_state")) == 1 and len(led.read("reports")) == 1
    assert final["active_alerts"] == ["aqi_unhealthy"]              # AQI peaks at 151 -> unhealthy
    assert len(led.read("drift_log")) == 8                         # model drift checks (no reference here)

    ctx2 = G.Context(ledger=led, registry=registry, features=features(), call=fake_llm, dry_run=True, log=lambda *a: None)
    second = G.run(ctx2)
    assert second["run_type"] == "hourly" and not second["new_alert"] and second["report_written"]
    assert led.read("reports").sort_values("run_ts")["trigger"].tolist() == ["new alert", "hourly update"]
    assert second["last_report_ts"] == final["last_report_ts"]      # an hourly update is not a daily edition
    assert len(led.read("forecasts")) == 8 * 24                    # same issue hour: rows replaced, not added


def test_graph_survives_a_missing_model(tmp_path):
    led = MemoryLedger()
    ctx = G.Context(ledger=led, registry=LocalRegistry(tmp_path), features=features(), dry_run=True, log=lambda *a: None)
    final = G.run(ctx)
    assert final["status"] == "failed" and len(final["errors"]) >= 8
    assert led.read("agent_state")["status"].iloc[0] == "failed"


def test_report_validation_accepts_nested_sections_and_synonyms():
    import json

    from src.agents import report as R
    nested = {"headline": "Smog thickens over Lahore by evening", "summary": "Hazy and cool.",
              "sections": {"Day Ahead": ["A cold", "morning."], "Air Quality": "Unhealthy."},
              "advice": "Wear a mask."}
    data = R.validate(json.dumps(nested))
    assert data["lede"] == "Hazy and cool." and data["the_day"] == "A cold morning." and data["air"] == "Unhealthy."
    with pytest.raises(ValueError):
        R.validate(json.dumps({"headline": "x", "summary": "y"}))
    with pytest.raises(ValueError, match="generic"):
        R.validate(json.dumps(dict(nested, headline="Lahore Weather Report for December 27")))


def test_hopsworks_ledger_appends_to_delta_and_reads_the_newest_row():
    from src.agents import ledger as L

    calls, stored = [], []

    class Query:
        def filter(self, f): return self
        def read(self): return pd.concat(stored, ignore_index=True)

    class FakeGroup:
        def insert(self, df, operation="upsert", write_options=None):
            calls.append(operation)
            stored.append(df)
        def select_all(self): return Query()

    class FakeFS:
        def get_or_create_feature_group(self, **kw):
            calls.append(kw)
            return FakeGroup()
        def get_feature_group(self, name, version):
            return FakeGroup()

    led = L.HopsworksLedger(fs=FakeFS())
    led.write("reports", [{"run_id": "r1", "headline": "old"}])
    stored[0]["written_ts"] = 1
    led.write("reports", [{"run_id": "r1", "headline": "new"}])
    assert calls[0]["time_travel_format"] == "DELTA" and calls[0]["stream"] is False
    assert "insert" in calls
    out = led.read("reports")
    assert out["headline"].tolist() == ["new"]
