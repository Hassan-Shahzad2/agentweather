import numpy as np
import pandas as pd

from src.features.imputation import fill_series, impute

IDX = pd.date_range("2026-12-01", periods=72, freq="h", tz="UTC", name="time")


def frame(**cols):
    df = pd.DataFrame(index=IDX)
    for k, v in cols.items():
        df[k] = v
    return df


def test_short_gap_is_forward_filled():
    s = pd.Series(np.arange(72, dtype=float), index=IDX)
    s.iloc[30:33] = np.nan                      # 3-hour gap
    filled, rule = fill_series(s)
    assert (filled.iloc[30:33] == 29).all() and (rule.iloc[30:33] == "ffill").all()


def test_long_gap_uses_same_hour_previous_day():
    s = pd.Series(np.arange(72, dtype=float), index=IDX)
    s.iloc[40:50] = np.nan                      # 10-hour gap
    filled, rule = fill_series(s)
    assert filled.iloc[45] == 45 - 24 and rule.iloc[45] == "prev_day"


def test_imputation_never_uses_the_future():
    s = pd.Series(np.arange(72, dtype=float), index=IDX)
    s.iloc[30:33] = np.nan
    changed = s.copy()
    changed.iloc[33:] = 1000.0                  # change only the hours AFTER the gap
    a, _ = fill_series(s)
    b, _ = fill_series(changed)
    assert a.iloc[:33].equals(b.iloc[:33])      # filled values do not depend on the future


def test_start_without_past_uses_secondary_source():
    s = pd.Series(np.nan, index=IDX)
    s.iloc[10:] = 5.0
    sec = pd.Series(7.0, index=IDX)
    filled, rule = fill_series(s, sec)
    assert filled.iloc[0] == 7.0 and rule.iloc[0] == "secondary"


def test_impossible_values_become_gaps_and_are_flagged():
    hum = pd.Series(50.0, index=IDX)
    hum.iloc[5] = 120.0
    df = impute(frame(humidity_pct=hum, temp_c=20.0, precip_mm=0.0, uv_index=0.0,
                      wind_speed_ms=1.0, wind_dir_deg=90.0, aqi_us=100.0))
    assert df["humidity_pct"].iloc[5] == 50.0 and bool(df["humidity_pct_imputed"].iloc[5])
    assert df.attrs["invalid_counts"]["humidity_pct"] == 1


def test_precipitation_gap_is_zero_only_flagged_or_from_second_source():
    p = pd.Series(0.5, index=IDX)
    p.iloc[10] = np.nan
    p.iloc[20] = np.nan
    owm = pd.Series(np.nan, index=IDX)
    owm.iloc[10] = 2.0
    df = impute(frame(precip_mm=p, owm_rain_mm=owm, temp_c=20.0, humidity_pct=50.0,
                      uv_index=0.0, wind_speed_ms=1.0, wind_dir_deg=90.0, aqi_us=100.0))
    assert df["precip_mm"].iloc[10] == 2.0 and df["precip_mm_fill"].iloc[10] == "secondary"
    assert df["precip_mm"].iloc[20] == 0.0 and df["precip_mm_fill"].iloc[20] == "zero_assumed"


def test_wind_direction_is_filled_through_sine_and_cosine():
    d = pd.Series(359.0, index=IDX)
    d.iloc[::2] = 1.0                           # alternates 1° and 359°: truly "north"
    d.iloc[30] = np.nan
    df = impute(frame(wind_dir_deg=d, temp_c=20.0, humidity_pct=50.0, precip_mm=0.0,
                      uv_index=0.0, wind_speed_ms=1.0, aqi_us=100.0))
    filled = df["wind_dir_deg"].iloc[30]
    assert filled < 2 or filled > 358            # never the meaningless average 180°
    assert df["wind_dir_deg"].iloc[29] == d.iloc[29]  # observed values are untouched
