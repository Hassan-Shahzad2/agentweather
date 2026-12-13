import pandas as pd

from src.features.store import (MemoryStore, from_raw_long, merge_raw, new_raw_rows,
                                to_feature_rows, to_raw_long)

T = pd.Timestamp("2026-12-06 07:05", tz="UTC")


def snap(value, fetched):
    return pd.DataFrame({"source": ["aqicn"], "observed_at": [pd.Timestamp("2026-12-05 17:30", tz="UTC")],
                         "fetched_at": [pd.Timestamp(fetched, tz="UTC")], "aqicn_aqi": [value],
                         "aqicn_dominant": ["pm25"]})


def test_long_rows_round_trip_numbers_and_text():
    long = to_raw_long([snap(161, "2026-12-06 07:07")], "Lahore")
    assert set(long["variable"]) == {"aqicn_aqi", "aqicn_dominant"}
    assert long.loc[long.variable == "aqicn_dominant", "value_str"].iloc[0] == "pm25"
    wide = from_raw_long(long, ["aqicn"])[0]
    assert wide["aqicn_aqi"].iloc[0] == 161 and wide["aqicn_dominant"].iloc[0] == "pm25"


def test_snapshot_is_written_once_and_never_overwritten():
    first = to_raw_long([snap(161, "2026-12-06 07:07")], "Lahore")
    again = to_raw_long([snap(999, "2026-12-06 08:07")], "Lahore")   # same reading, fetched later
    assert new_raw_rows(again, first).empty
    merged = merge_raw(first, again)
    assert merged.loc[merged.variable == "aqicn_aqi", "value"].iloc[0] == 161
    assert merged["fetched_at"].iloc[0] == pd.Timestamp("2026-12-06 07:07", tz="UTC")


def test_refetchable_source_takes_the_fresh_value():
    def om(v):
        return to_raw_long([pd.DataFrame({"source": ["open_meteo_air"], "observed_at": [T.floor("h")],
                                          "fetched_at": [T], "aqi_us": [v]})], "Lahore")
    merged = merge_raw(om(170), om(178))
    assert merged["value"].tolist() == [178]
    assert len(new_raw_rows(om(178), om(170))) == 1


def test_feature_rows_keep_a_fixed_schema_when_a_source_is_missing():
    idx = pd.date_range("2026-12-06", periods=3, freq="h", tz="UTC", name="time")
    df = pd.DataFrame({"temp_c": [1.0, 2.0, 3.0], "temp_c_fill": ["", "ffill", ""],
                       "temp_c_imputed": [False, True, False], "rain_occurred": [0, 1, 0]}, index=idx)
    cols = ["temp_c", "temp_c_fill", "temp_c_imputed", "rain_occurred", "owm_temp_c"]
    rows = to_feature_rows(df, "Lahore", cols)
    assert list(rows.columns) == ["city", "ts", "time", "computed_ts"] + cols
    assert rows["owm_temp_c"].dtype == "float64" and rows["temp_c_imputed"].dtype == "int64"
    assert rows["ts"].tolist() == [1796515200, 1796518800, 1796522400]


def test_memory_store_upserts_by_key():
    s = MemoryStore()
    idx = pd.date_range("2026-12-06", periods=2, freq="h", tz="UTC", name="time")
    s.write_features(to_feature_rows(pd.DataFrame({"temp_c": [1.0, 2.0]}, index=idx), "Lahore", ["temp_c"]))
    s.write_features(to_feature_rows(pd.DataFrame({"temp_c": [5.0]}, index=idx[1:]), "Lahore", ["temp_c"]))
    assert s.features["temp_c"].tolist() == [1.0, 5.0]


def test_hopsworks_groups_use_iceberg_appends_and_the_right_keys():
    from src.features.store import HopsworksStore

    calls = []

    class FakeGroup:
        def insert(self, rows, operation="upsert", write_options=None):
            calls.append(("insert", len(rows), operation, write_options))

    class FakeFS:
        def get_or_create_feature_group(self, **kw):
            calls.append(kw)
            return FakeGroup()

    store = HopsworksStore()
    store._fs = FakeFS()
    raw = to_raw_long([snap(161, "2026-12-06 07:07")], "Lahore")
    store.write_raw(raw)
    meta = calls[0]
    assert meta["time_travel_format"] == "ICEBERG" and meta["primary_key"] == ["city", "source", "variable", "ts"]
    # no paid Hopsworks job: not a streaming group, no statistics job, no HUDI precombine
    assert meta["stream"] is False and meta["statistics_config"] is False
    assert "hudi_precombine_key" not in meta and meta["event_time"] == "time"
    assert calls[1] == ("insert", 2, "insert", None)


def test_newest_rows_keeps_the_latest_write_per_key():
    from src.features.store import newest_rows

    df = pd.DataFrame({"city": ["L"] * 4, "ts": [1, 2, 1, 2], "computed_ts": [10, 10, 20, 5],
                       "temp_c": [1.0, 2.0, 3.0, 4.0]})
    out = newest_rows(df, ["city", "ts"], "computed_ts").sort_values("ts")
    assert out["temp_c"].tolist() == [3.0, 2.0]
    only_key = newest_rows(df[["ts"]], ["city", "ts"], "computed_ts")   # a key-only read
    assert sorted(only_key["ts"]) == [1, 2]


def test_hopsworks_read_returns_one_row_per_key():
    from src.features.store import FEATURES_FG, HopsworksStore

    stored = pd.DataFrame({"city": ["L", "L", "L"], "ts": [3600, 3600, 7200],
                           "time": ["1970-01-01 01:00Z", "1970-01-01 01:00Z", "1970-01-01 02:00Z"],
                           "computed_ts": [1, 2, 1], "temp_c": [1.0, 9.0, 2.0]})

    class Col:
        def __ge__(self, o): return self
        def __le__(self, o): return self
        def __and__(self, o): return self

    class Query:
        def filter(self, f): return self
        def read(self): return stored.copy()

    class FakeGroup:
        ts = Col()
        def select_all(self): return Query()

    class FakeFS:
        def get_feature_group(self, name, version):
            return FakeGroup()

    store = HopsworksStore()
    store._fs = FakeFS()
    out = store._read(FEATURES_FG, pd.Timestamp(0, tz="UTC"), pd.Timestamp(9999, unit="s", tz="UTC"))
    assert out.sort_values("ts")["temp_c"].tolist() == [9.0, 2.0]


def test_hopsworks_write_retries_a_dropped_upload():
    from src.features.store import HopsworksStore

    attempts = []

    class FlakyGroup:
        def insert(self, rows, operation="upsert", write_options=None):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("KafkaError: Broker transport failure")

    class FakeFS:
        def get_or_create_feature_group(self, **kw):
            return FlakyGroup()

    waits = []
    store = HopsworksStore(sleep=waits.append)
    store._fs = FakeFS()
    store.write_raw(to_raw_long([snap(161, "2026-12-06 07:07")], "Lahore"))
    assert len(attempts) == 3 and waits == [15.0, 30.0]


def test_failed_hopsworks_job_is_not_retried():
    import pytest

    from src.features.store import HopsworksStore

    class JobExecutionException(Exception):
        pass

    attempts = []

    class FailingGroup:
        def insert(self, rows, operation="upsert", write_options=None):
            attempts.append(1)
            raise JobExecutionException("The Hopsworks Job failed")

    class FakeFS:
        def get_or_create_feature_group(self, **kw):
            return FailingGroup()

    store = HopsworksStore(sleep=lambda s: None)
    store._fs = FakeFS()
    with pytest.raises(JobExecutionException):
        store.write_raw(to_raw_long([snap(161, "2026-12-06 07:07")], "Lahore"))
    assert len(attempts) == 1
