"""Dashboard helpers: they must work on real-looking logs and never crash on empty ones."""

import numpy as np
import pandas as pd

from src.dashboard import views as V

T0 = 1_796_860_800  # a whole UTC hour


def forecasts(issue=T0, value=100.0, written=1):
    rows = []
    for metric in ("aqi_us", "temp_c", "wind_dir"):
        for h in range(1, 25):
            rows.append({"run_id": f"r{issue}", "issue_ts": issue, "target_ts": issue + 3600 * h, "horizon_h": h,
                         "metric": metric, "value": value + h, "unit": "x", "model_name": f"aw_{metric}",
                         "model_version": 1, "model_family": "ridge", "written_ts": written})
    return pd.DataFrame(rows)


def observed(hours=48, end=T0):
    idx = pd.date_range(end=pd.Timestamp(end, unit="s", tz="UTC"), periods=hours, freq="h")
    return pd.DataFrame({"aqi_us": np.arange(hours, dtype=float), "temp_c": 20.0, "wind_speed_ms": 3.0,
                         "wind_dir_sin": 1.0, "wind_dir_cos": 0.0}, index=idx)


def test_latest_forecast_keeps_newest_issue_and_rewrite():
    f = pd.concat([forecasts(T0 - 3600), forecasts(T0, 100, written=1), forecasts(T0, 200, written=2)])
    latest = V.latest_forecast(f)
    assert set(latest["issue_ts"]) == {T0}
    assert len(latest) == 3 * 24
    assert latest.loc[(latest["metric"] == "aqi_us") & (latest["horizon_h"] == 24), "value"].item() == 224
    assert str(latest["time"].dt.tz) == V.TZ


def test_cards_and_chart_table():
    latest = V.latest_forecast(forecasts())
    cards = V.metric_cards(latest, observed())
    assert [c["metric"] for c in cards] == ["aqi_us", "temp_c", "wind_dir"]
    aqi = cards[0]
    assert aqi["now"] == 47 and aqi["in_24h"] == 124 and aqi["low"] == 101 and aqi["high"] == 124
    df = V.history_and_forecast(latest, observed(), "aqi_us", hours_back=10)
    assert (df["kind"] == "observed").sum() == 10 and (df["kind"] == "forecast").sum() == 24


def test_alerts_latest_run_worst_first():
    base = {"run_ts": T0, "issue_ts": T0, "metric": "aqi_us", "value": 1.0, "threshold": 1.0, "peak_ts": T0,
            "message": "m", "is_new": 1, "source": "llm", "llm_model": "x", "audience": "general_public"}
    rows = [dict(base, run_id="old", run_ts=T0 - 3600, rule="gale", hazard="g", level="severe"),
            dict(base, run_id="new", rule="aqi_sensitive", hazard="a", level="advisory"),
            dict(base, run_id="new", rule="aqi_very_unhealthy", hazard="b", level="severe")]
    a = V.active_alerts(pd.DataFrame(rows))
    assert list(a["rule"]) == ["aqi_very_unhealthy", "aqi_sensitive"]
    none = pd.DataFrame([dict(base, run_id="n", rule="none", hazard="none", level="none")])
    assert V.active_alerts(none).empty and V.alert_history(none).empty


def test_drift_latest_and_events():
    d = pd.DataFrame([
        {"run_id": "a", "run_ts": T0, "metric": "aqi_us", "drift_type": "data", "score": 3.0, "threshold": 2.5,
         "drifted": 1, "n": 168, "detail": "{}", "action_taken": "retraining started"},
        {"run_id": "b", "run_ts": T0 + 3600, "metric": "aqi_us", "drift_type": "data", "score": 1.0,
         "threshold": 2.5, "drifted": 0, "n": 168, "detail": "{}", "action_taken": "none"}])
    latest = V.drift_latest(d)
    assert len(latest) == 1 and latest["share_of_threshold"].item() == 0.4
    assert len(V.drift_events(d)) == 1


def test_forecast_errors_match_observed_hours():
    f = forecasts(issue=T0 - 24 * 3600)
    e = V.forecast_errors(f, observed(hours=72, end=T0))
    assert set(e["metric"]) == {"aqi_us", "temp_c", "wind_dir"}
    wd = e[e["metric"] == "wind_dir"]["error"].item()          # 124° forecast vs 90° observed
    assert abs(wd - 34) < 1e-6


def test_everything_accepts_empty_logs():
    empty = pd.DataFrame()
    assert V.latest_forecast(empty).empty and V.metric_cards(empty, empty) == []
    assert V.history_and_forecast(empty, empty, "aqi_us").empty
    assert V.active_alerts(empty).empty and V.alert_history(empty).empty and V.latest_report(empty) is None
    assert V.run_timeline(empty).empty and V.llm_summary(empty).empty and V.failed_calls(empty).empty
    assert V.drift_latest(empty).empty and V.drift_events(empty).empty
    assert V.forecast_errors(empty, empty).empty
    assert V.wind_dir_name(350) == "N" and V.wind_dir_name(225) == "SW"


def test_wind_direction_now_and_history_come_from_degrees_or_sin_cos():
    obs = observed()                                    # sin 1, cos 0 -> 90 degrees
    assert V.observed_series(obs, "wind_dir").iloc[-1] == 90.0
    obs2 = obs.assign(wind_dir_deg=200.0)
    assert V.observed_series(obs2, "wind_dir").iloc[-1] == 200.0
    f = forecasts(T0)
    f = pd.concat([f, f[f["metric"] == "aqi_us"].assign(metric="wind_dir", value=100.0)])
    cards = {c["metric"]: c for c in V.metric_cards(V.latest_forecast(f), obs)}
    assert cards["wind_dir"]["now"] == 90.0
    df = V.history_and_forecast(V.latest_forecast(f), obs, "wind_dir", hours_back=5)
    assert (df["kind"] == "observed").sum() == 5


def test_forecast_ranges_from_model_errors():
    latest = V.latest_forecast(forecasts(T0))
    models = {"aqi_us": {"interval": {"level": 0.8, "lower": [-10.0] * 24, "upper": [20.0] * 24}}}
    r = V.with_ranges(latest, models)
    a = r[(r["metric"] == "aqi_us") & (r["horizon_h"] == 24)].iloc[0]
    assert a["lower"] == a["value"] - 10 and a["upper"] == a["value"] + 20
    assert r[r["metric"] == "temp_c"]["lower"].isna().all()           # no interval stored: no range
    cards = {c["metric"]: c for c in V.metric_cards(r, observed())}
    assert cards["aqi_us"]["upper_24h"] - cards["aqi_us"]["lower_24h"] == 30
    df = V.history_and_forecast(r, observed(), "aqi_us", hours_back=5)
    assert df.loc[df["kind"] == "forecast", "lower"].notna().all()
    assert V.with_ranges(latest, {})["lower"].isna().all()


def test_live_models_table_and_shap_targets():
    models = {"temp_c": {"family": "lstm", "version": 9, "primary_score": "rmse", "naive_score_h24": 1.6,
                         "validation_scores_h24": {"rmse": 1.4, "mae": 1.0, "r2": 0.95},
                         "refit_window": ["2022-08-05", "2026-12-28 00:00:00+00:00"], "trained_at": "2026-12-29T07:51"},
              "wind_dir": {"family": "ridge", "version": 4, "primary_score": "circular_mae_deg",
                           "naive_score_h24": 53.0, "validation_scores_h24": {"circular_mae_deg": 42.0, "mae": 42.0}},
              "aqi_us": {"family": "sarimax", "version": 1}}
    t = V.live_models(models)
    row = t[t["Metric"] == "Temperature"].iloc[0]
    assert row["Model"] == "LSTM" and row["MAE"] == 1.0 and row["R²"] == 0.95 and row["Fitted on data up to"] == "2026-12-28"
    assert round(t[t["Metric"] == "Wind direction"]["Better than naive (%)"].iloc[0], 1) == 20.8
    s = V.shap_targets(models)
    assert "temp_c" in s and "wind_dir_sin" in s and "aqi_us" not in s       # SARIMAX has no inputs to explain
    import pandas as pd
    r = pd.read_csv("reports/models/results_h24.csv")
    c = V.family_comparison(r, "test")
    assert "LSTM" in c.columns and c.iloc[0]["Ridge"].count("/") == 2
