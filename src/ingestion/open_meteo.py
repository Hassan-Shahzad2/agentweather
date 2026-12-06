"""Open-Meteo clients (no key). The backbone source: targets, history and live data.

All functions return a "raw" DataFrame: one row per hour with
  source       which API the row came from
  observed_at  the hour the values belong to (UTC)
  fetched_at   when we downloaded it (UTC)
  ...values    renamed to our project names (see docs/data_sources.md)
Values are stored exactly as the API sent them; cleaning happens later (imputation.py).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.ingestion.http import get_json
from src.utils.config import get_settings

# Open-Meteo name -> project name. Units: °C, %, mm, hPa, m/s (we ask for m/s), degrees.
WEATHER_VARS = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precip_mm",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "wind_gusts_10m": "wind_gust_ms",
    "dew_point_2m": "dew_point_c",
    "cloud_cover": "cloud_cover_pct",
    "pressure_msl": "pressure_hpa",
    "is_day": "is_day",
}

# Air Quality API. Concentrations in µg/m³; us_aqi is the US EPA index (0-500).
AIR_VARS = {
    "us_aqi": "aqi_us",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "dust": "dust",
}

CHUNK_DAYS = 180  # long history is fetched in half-year pieces (fair use, smaller replies)


def _om() -> dict:
    return get_settings()["sources"]["open_meteo"]


def _base_params() -> dict:
    city = get_settings()["city"]
    return {"latitude": city["latitude"], "longitude": city["longitude"], "timezone": "UTC"}


def _to_frame(payload: dict, names: dict, source: str) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({"observed_at": pd.to_datetime(hourly["time"], utc=True)})
    for api_name, our_name in names.items():
        df[our_name] = pd.to_numeric(pd.Series(hourly.get(api_name)), errors="coerce")
    df.insert(0, "source", source)
    df.insert(2, "fetched_at", pd.Timestamp.now(tz="UTC").floor("s"))
    return df


def _chunks(start: date, end: date):
    while start <= end:
        stop = min(start + timedelta(days=CHUNK_DAYS - 1), end)
        yield start, stop
        start = stop + timedelta(days=1)


def _drop_future(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only hours that have already happened. Forecast hours are not observations."""
    now_hour = pd.Timestamp.now(tz="UTC").floor("h")
    return df[df["observed_at"] <= now_hour].reset_index(drop=True)


def fetch_weather_history(start: date, end: date) -> pd.DataFrame:
    """Hourly weather and UV from the Historical Forecast API (archive of the live models)."""
    parts = []
    for a, b in _chunks(start, end):
        params = {**_base_params(), "start_date": a.isoformat(), "end_date": b.isoformat(),
                  "hourly": ",".join(WEATHER_VARS), "wind_speed_unit": "ms"}
        parts.append(_to_frame(get_json(_om()["historical_forecast_url"], params),
                               WEATHER_VARS, "open_meteo_weather_hist"))
    return _drop_future(pd.concat(parts, ignore_index=True))


def fetch_weather_recent(past_days: int = 3) -> pd.DataFrame:
    """Last `past_days` days of hourly weather from the live Forecast API (future hours dropped)."""
    params = {**_base_params(), "past_days": past_days, "forecast_days": 1,
              "hourly": ",".join(WEATHER_VARS), "wind_speed_unit": "ms"}
    return _drop_future(_to_frame(get_json(_om()["forecast_url"], params),
                                  WEATHER_VARS, "open_meteo_weather_live"))


def fetch_air_quality(start: date, end: date) -> pd.DataFrame:
    """Hourly US AQI and pollutants from the Air Quality API (history and recent days alike)."""
    parts = []
    for a, b in _chunks(start, end):
        params = {**_base_params(), "start_date": a.isoformat(), "end_date": b.isoformat(),
                  "hourly": ",".join(AIR_VARS)}
        parts.append(_to_frame(get_json(_om()["air_quality_url"], params), AIR_VARS, "open_meteo_air"))
    return _drop_future(pd.concat(parts, ignore_index=True))
