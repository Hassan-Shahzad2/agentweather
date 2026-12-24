"""Drift detection: synthetic data shift, inflated forecast errors, cooldown and actions."""

import numpy as np
import pandas as pd

from src.monitoring import actions
from src.monitoring import drift as Dr


def history(years=3, seed=0):
    idx = pd.date_range("2022-01-01", periods=24 * 365 * years, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    n = np.arange(len(idx))
    season = np.sin(2 * np.pi * idx.dayofyear / 365)
    f = pd.DataFrame(index=idx)
    # weekly weather swings (persistent noise) on top of season and daily cycle
    weekly = np.repeat(rng.normal(0, 1, len(idx) // 168 + 1), 168)[: len(idx)]
    for col in ["temp_c", "dew_point_c", "cloud_cover_pct", "pressure_hpa", "humidity_pct",
                "aqi_us", "pm2_5", "pm10", "wind_speed_ms", "wind_gust_ms", "uv_index",
                "wind_dir_sin", "wind_dir_cos"]:
        f[col] = 10 * season + 3 * np.sin(2 * np.pi * n / 24) + 2 * weekly + rng.normal(0, 1, len(idx))
    return f


def test_same_season_is_not_drift_but_a_shift_is():
    f = history()
    train_end = pd.Timestamp("2023-12-31 23:00", tz="UTC")
    end = pd.Timestamp("2024-07-01", tz="UTC")
    live = f.loc[end - pd.Timedelta(days=7):end]
    ref = Dr.seasonal_reference(f, end, train_end)
    normal = Dr.data_drift(live, ref)
    assert not any(c["drifted"] for c in normal)
    shifted = live.copy()
    shifted[:] = shifted.to_numpy() + 15                         # a broken sensor / new regime
    assert all(c["drifted"] for c in Dr.data_drift(shifted, ref))


def test_reference_windows_cover_the_same_season_in_each_training_year():
    wins = Dr.reference_windows(pd.Timestamp("2026-12-11", tz="UTC"), pd.Timestamp("2022-08-05", tz="UTC"),
                                pd.Timestamp("2025-08-31", tz="UTC"))
    assert [w[0].year for w in wins] == [2024, 2023, 2022]          # Dec 2025 is after training
    assert all(w[0].month in (11, 12) for w in wins)


def forecasts_and_obs(error):
    idx = pd.date_range("2026-12-01", periods=24 * 8, freq="h", tz="UTC")
    obs = pd.DataFrame({"temp_c": 20.0, "wind_speed_ms": 3.0, "wind_dir_sin": 0.0, "wind_dir_cos": 1.0}, index=idx)
    ts = ((idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
    fc = pd.DataFrame({"metric": "temp_c", "horizon_h": 24, "issue_ts": ts - 86400, "target_ts": ts,
                       "value": 20.0 + error})
    return fc, obs, int(ts[-1])


def test_model_drift_needs_enough_forecasts_and_flags_inflated_errors():
    fc, obs, now = forecasts_and_obs(error=1.0)
    errs = Dr.matured_errors(fc, obs)
    ok = Dr.model_drift(errs, {"temp_c": 1.0}, now)[0]
    assert ok["n"] >= Dr.MIN_MATURED and abs(ok["score"] - 1.0) < 1e-9 and not ok["drifted"]
    fc, obs, now = forecasts_and_obs(error=3.0)                       # errors 3x the validation MAE
    bad = Dr.model_drift(Dr.matured_errors(fc, obs), {"temp_c": 1.0}, now)[0]
    assert bad["drifted"] and bad["score"] > Dr.MAE_RATIO_THRESHOLD
    few = Dr.model_drift(Dr.matured_errors(fc.head(10), obs), {"temp_c": 1.0}, now)[0]
    assert not few["drifted"] and "waiting" in few["detail"]["status"]


def test_matured_errors_work_with_any_time_unit():
    """pandas 3 reads Unix seconds as datetime64[s]; pandas 2 as [ns]. Both must match the forecasts."""
    fc, obs, _ = forecasts_and_obs(error=1.0)
    for unit in ("s", "us", "ns"):
        o = obs.copy()
        o.index = o.index.as_unit(unit)
        assert len(Dr.matured_errors(fc, o)) == len(Dr.matured_errors(fc, obs)) > 0


class FakeSession:
    def __init__(self, open_issues=None):
        self.posts, self.open_issues = [], open_issues or []

    def get(self, url, params=None, timeout=None):
        issues = self.open_issues

        class R:
            status_code = 200

            def json(self):
                return issues
        return R()

    def post(self, url, json=None, timeout=None):
        self.posts.append(url)

        class R:
            status_code = 201 if url.endswith("/issues") else 204

            def json(self):
                return {"number": 7}
        return R()


def test_drift_action_alerts_team_retrains_once_then_cools_down():
    s = FakeSession()
    events = [{"metric": "aqi_us", "drift_type": "data", "score": 4.0, "threshold": 2.5, "n": 168}]
    done = actions.act(events, pd.DataFrame(), "run1", 1000, github=lambda: (s, "o/r"))
    assert "issue #7" in done and "retraining started" in done and len(s.posts) == 2
    log = pd.DataFrame({"run_ts": [1000], "action_taken": [done]})
    again = actions.act(events, log, "run2", 1000 + 3600, github=lambda: (s, "o/r"))
    assert "cooldown" in again and len(s.posts) == 3                 # issue only, no second retrain
    later = actions.act(events, log, "run3", 1000 + 25 * 3600, github=lambda: (s, "o/r"))
    assert "retraining started" in later
    assert actions.act(events, log, "r", 0, dry_run=True).startswith("dry run")
    assert actions.act([], log, "r", 0) == "none"


def test_no_second_issue_while_the_same_drift_issue_is_open():
    events = [{"metric": "aqi_us", "drift_type": "model", "score": 1.7, "threshold": 1.5, "n": 130}]
    title, _ = actions.issue_text(events, "x")
    s = FakeSession(open_issues=[{"number": 1, "title": title}])
    done = actions.act(events, pd.DataFrame(), "run1", 1000, github=lambda: (s, "o/r"))
    assert "already alerted (issue #1" in done
    assert not any(u.endswith("/issues") for u in s.posts)            # no new issue
    assert "retraining started" in done                               # retraining still runs
    other = FakeSession(open_issues=[{"number": 1, "title": "Drift detected: temp_c (data)"}])
    assert "issue #7" in actions.act(events, pd.DataFrame(), "r", 1000, github=lambda: (other, "o/r"))
