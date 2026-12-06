"""AQICN client (key AQICN_TOKEN). Nearest live station: Golden Temple, Amritsar (idx 11321).

Only "now" is available (no free history), and the reading is often 5-14 hours old.
We store it at its REAL observation time (station time converted to UTC), never at fetch time.
Pollutant `iaqi` values are AQI sub-indices, not concentrations.
"""

from __future__ import annotations

import pandas as pd

from src.ingestion.http import get_json
from src.utils.config import get_secret, get_settings


def parse_feed(payload: dict) -> pd.DataFrame:
    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN returned status {payload.get('status')!r}: {str(payload.get('data'))[:100]}")
    d = payload["data"]
    iaqi = {k: v.get("v") for k, v in d.get("iaqi", {}).items()}
    observed = pd.Timestamp(d["time"]["iso"]).tz_convert("UTC")  # e.g. 2026-12-05T23:00:00+05:30
    fetched = pd.Timestamp.now(tz="UTC").floor("s")
    aqi = pd.to_numeric(d.get("aqi"), errors="coerce")  # "-" when the station has no value
    return pd.DataFrame([{
        "source": "aqicn",
        "observed_at": observed,
        "fetched_at": fetched,
        "aqicn_station_idx": d.get("idx"),
        "aqicn_aqi": aqi,
        "aqicn_dominant": d.get("dominentpol"),  # sic: the API spells it this way
        "aqicn_pm25_sub": iaqi.get("pm25"),
        "aqicn_pm10_sub": iaqi.get("pm10"),
        "aqicn_temp_c": iaqi.get("t"),
        "aqicn_humidity_pct": iaqi.get("h"),
        "aqicn_age_h": round((fetched - observed).total_seconds() / 3600, 2),
    }])


def fetch_station() -> pd.DataFrame:
    cfg = get_settings()["sources"]["aqicn"]
    payload = get_json(f"{cfg['base_url']}/feed/@{cfg['station_idx']}/",
                       {"token": get_secret("AQICN_TOKEN")})
    return parse_feed(payload)
