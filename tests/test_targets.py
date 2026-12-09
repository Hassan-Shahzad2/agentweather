import numpy as np
import pandas as pd
import pytest

from src.features.targets import COLUMNS, check_targets, make_targets

IDX = pd.date_range("2026-12-01", periods=72, freq="h", tz="UTC", name="time")


def hourly():
    n = len(IDX)
    df = pd.DataFrame({"aqi_us": np.arange(n, dtype=float), "temp_c": np.arange(n) / 2,
                       "precip_mm": 0.0, "rain_occurred": 0, "humidity_pct": 50.0, "uv_index": 1.0,
                       "wind_speed_ms": 2.0, "wind_dir_sin": 0.0, "wind_dir_cos": 1.0,
                       "wind_dir_deg": 0.0}, index=IDX)
    for m in ("aqi_us", "temp_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms", "wind_dir_deg"):
        df[f"{m}_imputed"] = False
    return df


def test_target_is_the_value_24_hours_later():
    df = hourly()
    t = make_targets(df)
    assert t.loc[IDX[5], "target_aqi_us"] == df.loc[IDX[29], "aqi_us"]
    assert t.loc[IDX[5], "target_time"] == IDX[29]
    assert list(t.columns) == COLUMNS
    check_targets(df, t)


def test_newest_24_hours_have_no_target():
    t = make_targets(hourly())
    assert t.index.max() == IDX[-1] - pd.Timedelta(hours=24)
    assert len(t) == len(IDX) - 24


def test_imputed_label_hour_is_flagged():
    df = hourly()
    df.loc[IDX[40], "aqi_us_imputed"] = True
    t = make_targets(df)
    assert t.loc[IDX[16], "target_aqi_us_imputed"] == 1 and t.loc[IDX[16], "target_any_imputed"] == 1
    assert t.loc[IDX[15], "target_any_imputed"] == 0


def test_a_missing_hour_is_refused_instead_of_shifting_wrongly():
    with pytest.raises(ValueError):
        make_targets(hourly().drop(IDX[10]))


def test_issue_window():
    t = make_targets(hourly(), IDX[10], IDX[20])
    assert t.index.min() == IDX[10] and t.index.max() == IDX[20]
