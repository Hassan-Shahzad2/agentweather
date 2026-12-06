import pandas as pd

from src.ingestion.aqicn import parse_feed
from src.ingestion.openweather import parse_air_pollution, parse_current_weather


def test_aqicn_observation_time_is_converted_to_utc():
    payload = {"status": "ok", "data": {
        "idx": 11321, "aqi": 161, "dominentpol": "pm25",
        "time": {"iso": "2026-12-05T23:00:00+05:30"},
        "iaqi": {"pm25": {"v": 161}, "pm10": {"v": 114}, "t": {"v": 13}, "h": {"v": 87}}}}
    row = parse_feed(payload).iloc[0]
    assert row["observed_at"] == pd.Timestamp("2026-12-05 17:30", tz="UTC")
    assert row["aqicn_aqi"] == 161 and row["aqicn_pm25_sub"] == 161


def test_aqicn_missing_value_dash_becomes_nan():
    payload = {"status": "ok", "data": {"idx": 1, "aqi": "-", "time": {"iso": "2026-12-05T23:00:00+05:30"}}}
    assert pd.isna(parse_feed(payload).iloc[0]["aqicn_aqi"])


def test_openweather_missing_rain_means_zero_mm():
    payload = {"dt": 1796540748, "main": {"temp": 18.99, "humidity": 55, "pressure": 1016},
               "wind": {"speed": 3.09, "deg": 40}, "clouds": {"all": 0}}
    row = parse_current_weather(payload).iloc[0]
    assert row["owm_rain_mm"] == 0.0
    assert row["observed_at"] == pd.Timestamp(1796540748, unit="s", tz="UTC")


def test_openweather_air_pollution_rows():
    payload = {"list": [{"dt": 1796540400, "main": {"aqi": 5},
                         "components": {"pm2_5": 141.46, "pm10": 164.65, "o3": 102.41}}]}
    df = parse_air_pollution(payload)
    assert len(df) == 1 and df["owm_pm2_5"].iloc[0] == 141.46 and df["owm_aqi_1_5"].iloc[0] == 5
