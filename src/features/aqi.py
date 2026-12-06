"""US EPA AQI from pollutant concentrations, so every AQI we use is on the same 0-500 scale.

OpenWeather gives concentrations (µg/m³) and its own 1-5 index; AQICN gives sub-indices.
We never mix scales: OpenWeather PM2.5/PM10 are converted here with the EPA method
(24-hour average, truncation, breakpoint table, linear interpolation).
Breakpoints: EPA, PM2.5 table as revised in 2024.
"""

from __future__ import annotations

import math

import pandas as pd

# (C_low, C_high, I_low, I_high)
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500),
]
PM10_BREAKPOINTS = [
    (0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
    (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500),
]


def _index(c: float, table, decimals: int) -> float:
    if c is None or (isinstance(c, float) and math.isnan(c)) or c < 0:
        return float("nan")
    factor = 10 ** decimals
    c = math.floor(c * factor) / factor  # EPA truncates, it does not round
    if c > table[-1][1]:
        return 500.0
    for c_lo, c_hi, i_lo, i_hi in table:
        if c <= c_hi:
            return float(round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo) + i_lo))
    return 500.0


def pm25_to_aqi(c: float) -> float:
    """24-hour mean PM2.5 (µg/m³) -> US AQI."""
    return _index(c, PM25_BREAKPOINTS, 1)


def pm10_to_aqi(c: float) -> float:
    """24-hour mean PM10 (µg/m³) -> US AQI."""
    return _index(c, PM10_BREAKPOINTS, 0)


def us_aqi_from_hourly_pm(pm25: pd.Series, pm10: pd.Series, min_hours: int = 18) -> pd.Series:
    """Hourly US AQI from hourly PM series: trailing 24 h means (past only), max of the two.

    Needs at least `min_hours` of the last 24 hours, otherwise NaN.
    """
    m25 = pm25.rolling(24, min_periods=min_hours).mean()
    m10 = pm10.rolling(24, min_periods=min_hours).mean()
    a25 = m25.map(pm25_to_aqi)
    a10 = m10.map(pm10_to_aqi)
    return pd.concat([a25, a10], axis=1).max(axis=1, skipna=True)
