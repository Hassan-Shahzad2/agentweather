import math

import pandas as pd

from src.features.aqi import pm10_to_aqi, pm25_to_aqi, us_aqi_from_hourly_pm


def test_pm25_breakpoints():
    assert pm25_to_aqi(0.0) == 0
    assert pm25_to_aqi(9.0) == 50
    assert pm25_to_aqi(9.05) == 50          # truncated to 9.0, not rounded up
    assert pm25_to_aqi(35.4) == 100
    assert pm25_to_aqi(55.5) == 151
    assert pm25_to_aqi(141.46) == 217       # Lahore, 2026-12-06 (OpenWeather)
    assert pm25_to_aqi(1000) == 500         # above the table: capped


def test_pm10_breakpoints():
    assert pm10_to_aqi(54) == 50
    assert pm10_to_aqi(54.9) == 50          # truncated to 54
    assert pm10_to_aqi(164.65) == 105


def test_invalid_concentrations_give_nan():
    assert math.isnan(pm25_to_aqi(float("nan")))
    assert math.isnan(pm25_to_aqi(-1))


def test_hourly_aqi_uses_past_24h_mean_and_max_of_pollutants():
    idx = pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC")
    pm25 = pd.Series(30.0, index=idx)
    pm10 = pd.Series(400.0, index=idx)      # PM10 is worse here, so it decides the AQI
    aqi = us_aqi_from_hourly_pm(pm25, pm10, min_hours=18)
    assert aqi.iloc[:17].isna().all()       # fewer than 18 hours of history
    assert aqi.iloc[-1] == pm10_to_aqi(400)
