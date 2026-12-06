import pandas as pd

from src.features.fusion import fuse


def raw(source, times, **cols):
    return pd.DataFrame({"source": source, "observed_at": pd.to_datetime(times, utc=True),
                         "fetched_at": pd.Timestamp("2026-12-06 08:00", tz="UTC"), **cols})


def test_one_row_per_hour_even_with_a_missing_hour():
    om = raw("open_meteo", ["2026-12-06 00:00", "2026-12-06 01:00", "2026-12-06 03:00"], temp_c=[10, 11, 13])
    df = fuse([om], "2026-12-06 00:00", "2026-12-06 03:00")
    assert len(df) == 4 and not df.index.duplicated().any()
    assert pd.isna(df.loc["2026-12-06 02:00+00:00", "temp_c"])   # the gap is kept, not invented


def test_duplicate_readings_keep_the_latest_observation():
    owm = raw("owm_weather", ["2026-12-06 05:10", "2026-12-06 05:50"], owm_temp_c=[18.0, 19.0])
    df = fuse([owm], "2026-12-06 05:00", "2026-12-06 05:00")
    assert df["owm_temp_c"].iloc[0] == 19.0


def test_alignment_uses_observation_time_converted_to_utc():
    # AQICN: observed 23:00 India time (+05:30) = 17:30 UTC -> hour 17:00 UTC, whatever the fetch time
    aq = raw("aqicn", [pd.Timestamp("2026-12-05T23:00:00+05:30")], aqicn_aqi=[161])
    df = fuse([aq], "2026-12-05 16:00", "2026-12-06 07:00")
    assert df.loc["2026-12-05 17:00+00:00", "aqicn_aqi"] == 161
    assert df["aqicn_aqi"].notna().sum() == 1


def test_first_table_wins_and_later_tables_only_fill_gaps():
    live = raw("live", ["2026-12-06 00:00"], temp_c=[20.0])
    hist = raw("hist", ["2026-12-06 00:00", "2026-12-06 01:00"], temp_c=[99.0, 21.0])
    df = fuse([live, hist], "2026-12-06 00:00", "2026-12-06 01:00")
    assert df["temp_c"].tolist() == [20.0, 21.0]


def test_sources_are_never_averaged():
    om = raw("open_meteo", ["2026-12-06 07:00"], temp_c=[18.9])
    owm = raw("owm_weather", ["2026-12-06 07:05"], owm_temp_c=[19.0])
    df = fuse([om, owm], "2026-12-06 07:00", "2026-12-06 07:00")
    assert df["temp_c"].iloc[0] == 18.9 and df["owm_temp_c"].iloc[0] == 19.0
