import numpy as np
import pandas as pd

from src.eda import analysis as A

IDX = pd.date_range("2024-01-01", periods=24 * 60, freq="h", tz="UTC")


def frame():
    n = np.arange(len(IDX))
    df = pd.DataFrame(index=IDX)
    df["hour_local"] = (IDX.hour + 5) % 24
    df["month"] = IDX.month
    df["temp_c"] = 20 + 8 * np.sin(2 * np.pi * n / 24)
    df["humidity_pct"] = 60 - 20 * np.sin(2 * np.pi * n / 24)
    df["wind_dir_deg"] = np.where(n % 2 == 0, 350.0, 10.0)
    df["wind_speed_ms"] = 3.0
    df["pm2_5"] = 80.0
    return df


def test_summary_and_outliers():
    s = pd.Series([1.0] * 99 + [1000.0], index=IDX[:100])
    out = A.summary(s)
    assert out["count"] == 100 and out["max"] == 1000.0
    df = pd.DataFrame({"aqi_us": s})
    o = A.outliers(df, "aqi_us")
    assert o["physical_errors"] == 1 and o["largest"][0]["value"] == 1000.0


def test_daily_cycle_shows_in_acf_and_profile():
    df = frame()
    acf, _ = A.acf_pacf(df["temp_c"], nlags=30)
    assert acf[24] > 0.95 and acf[12] < -0.95
    hourly, _ = A.profiles(df, "temp_c")
    assert len(hourly) == 24


def test_directions_are_never_averaged_as_numbers():
    df = frame()   # half 350 deg, half 10 deg: the real mean is north (0), not 180
    assert min(A.mean_direction(df["wind_dir_deg"]), 360 - A.mean_direction(df["wind_dir_deg"])) < 1e-6
    rose = A.wind_rose(df)
    assert abs(rose.to_numpy().sum() - 1) < 1e-9 and rose.loc[0].sum() == 1.0


def test_temp_humidity_move_against_each_other():
    assert A.temp_humidity(frame())["pearson"] < -0.99


def test_pm_glitch_runs_are_found():
    df = frame()
    df.iloc[100:130, df.columns.get_loc("pm2_5")] = 0.5
    g = A.pm_glitches(df)
    assert len(g) == 1 and g[0]["hours"] == 30
