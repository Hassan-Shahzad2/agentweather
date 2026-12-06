import numpy as np
import pandas as pd

from src.features.engineering import add_asof_snapshot, add_features, time_features

IDX = pd.date_range("2026-12-01", periods=96, freq="h", tz="UTC", name="time")


def base():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"temp_c": rng.normal(20, 3, 96), "aqi_us": rng.normal(150, 20, 96),
                         "precip_mm": rng.random(96), "wind_speed_ms": 2.0,
                         "wind_dir_deg": 90.0}, index=IDX)


def test_no_feature_uses_the_future():
    a = add_features(base())
    changed = base()
    changed.iloc[60:] += 1000                   # change only hours from 60 on
    b = add_features(changed)
    pd.testing.assert_frame_equal(a.iloc[:60], b.iloc[:60])


def test_lags_changes_and_rolling():
    df = add_features(base())
    t = df.index[30]
    assert df.loc[t, "temp_c_lag24h"] == df["temp_c"].iloc[6]
    assert np.isclose(df.loc[t, "temp_c_chg3h"], df["temp_c"].iloc[30] - df["temp_c"].iloc[27])
    assert np.isclose(df.loc[t, "aqi_us_mean6h"], df["aqi_us"].iloc[25:31].mean())
    assert np.isclose(df.loc[t, "precip_sum24h"], df["precip_mm"].iloc[7:31].sum())
    assert np.isnan(df["temp_c_lag24h"].iloc[23])   # not enough history yet


def test_wind_from_the_east_blows_toward_the_west():
    df = add_features(base())                   # 90° = wind FROM the east
    assert np.isclose(df["wind_u_ms"].iloc[0], -2.0) and np.isclose(df["wind_v_ms"].iloc[0], 0.0)


def test_time_features_use_lahore_local_time():
    f = time_features(pd.DatetimeIndex([pd.Timestamp("2026-12-05 20:00", tz="UTC")]))
    assert f["hour_local"].iloc[0] == 1          # 01:00 on Sunday in Lahore (UTC+5)
    assert f["day_of_week"].iloc[0] == 6 and f["is_weekend"].iloc[0] == 1


def test_late_snapshot_is_known_only_after_it_was_fetched():
    raw = pd.DataFrame({
        "observed_at": pd.to_datetime(["2026-12-01 03:00", "2026-12-01 05:00"], utc=True),
        "fetched_at": pd.to_datetime(["2026-12-01 10:07", "2026-12-01 12:07"], utc=True),
        "aqicn_aqi": [150.0, 170.0]})
    df = add_asof_snapshot(base(), raw, "aqicn", ["aqicn_aqi"])
    assert np.isnan(df.loc["2026-12-01 09:00+00:00", "aqicn_aqi_latest"])   # not fetched yet
    assert df.loc["2026-12-01 10:00+00:00", "aqicn_aqi_latest"] == 150.0
    assert df.loc["2026-12-01 10:00+00:00", "aqicn_latest_age_h"] == 7.0
    assert df.loc["2026-12-01 13:00+00:00", "aqicn_aqi_latest"] == 170.0
