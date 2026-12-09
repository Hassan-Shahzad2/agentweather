"""OpenWeather clients (key OPENWEATHER_API_KEY). Second source, kept as separate owm_ columns.

- Current Weather: only "now" (no free history), so it is collected hour by hour from Phase 2 on.
- Air Pollution: has free hourly history, so it covers the whole backfill window too.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.ingestion.http import get_json
from src.utils.config import get_secret, get_settings


def _base() -> str:
    return get_settings()["sources"]["openweather"]["base_url"]


def _params(**extra) -> dict:
    city = get_settings()["city"]
    return {"lat": city["latitude"], "lon": city["longitude"],
            "appid": get_secret("OPENWEATHER_API_KEY"), **extra}


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def parse_current_weather(payload: dict) -> pd.DataFrame:
    """Turn a Current Weather reply into one raw row. Observation time = field `dt` (UTC)."""
    main, wind = payload.get("main", {}), payload.get("wind", {})
    # The `rain` block is missing when it is dry, so missing means 0 mm, not "unknown".
    rain = payload.get("rain", {}).get("1h", 0.0)
    return pd.DataFrame([{
        "source": "owm_weather",
        "observed_at": pd.to_datetime(payload["dt"], unit="s", utc=True),
        "fetched_at": _now(),
        "owm_temp_c": main.get("temp"),
        "owm_humidity_pct": main.get("humidity"),
        "owm_pressure_hpa": main.get("pressure"),
        "owm_rain_mm": rain,
        "owm_wind_speed_ms": wind.get("speed"),
        "owm_wind_dir_deg": wind.get("deg"),
        "owm_cloud_pct": payload.get("clouds", {}).get("all"),
    }])


def fetch_current_weather() -> pd.DataFrame:
    payload = get_json(f"{_base()}/data/2.5/weather",
                       _params(units=get_settings()["sources"]["openweather"]["units"]))
    return parse_current_weather(payload)


def parse_air_pollution(payload: dict) -> pd.DataFrame:
    """Turn an Air Pollution reply (current or history) into raw rows, one per hour."""
    rows = []
    for item in payload.get("list", []):
        c = item.get("components", {})
        rows.append({
            "source": "owm_air",
            "observed_at": pd.to_datetime(item["dt"], unit="s", utc=True),
            "fetched_at": _now(),
            "owm_aqi_1_5": item.get("main", {}).get("aqi"),  # OpenWeather's own 1-5 scale
            "owm_pm2_5": c.get("pm2_5"), "owm_pm10": c.get("pm10"),
            "owm_no2": c.get("no2"), "owm_o3": c.get("o3"), "owm_so2": c.get("so2"),
            "owm_co": c.get("co"), "owm_nh3": c.get("nh3"),
        })
    cols = ["source", "observed_at", "fetched_at", "owm_aqi_1_5", "owm_pm2_5", "owm_pm10",
            "owm_no2", "owm_o3", "owm_so2", "owm_co", "owm_nh3"]
    return pd.DataFrame(rows, columns=cols)


def fetch_air_pollution_history(start: datetime, end: datetime) -> pd.DataFrame:
    """Hourly pollutant concentrations between two UTC datetimes (free, from 2020-11-27)."""
    parts = []
    t0, t1 = int(pd.Timestamp(start).timestamp()), int(pd.Timestamp(end).timestamp())
    step = 30 * 24 * 3600  # 30-day pieces: big requests timed out during the backfill
    while t0 <= t1:
        stop = min(t0 + step - 1, t1)
        parts.append(parse_air_pollution(
            get_json(f"{_base()}/data/2.5/air_pollution/history", _params(start=t0, end=stop))))
        t0 = stop + 1
    return pd.concat(parts, ignore_index=True) if parts else parse_air_pollution({})


def fetch_air_pollution_current() -> pd.DataFrame:
    return parse_air_pollution(get_json(f"{_base()}/data/2.5/air_pollution", _params()))
