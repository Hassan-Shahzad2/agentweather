# Feature Store and hourly pipeline

Code: `pipelines/feature_pipeline.py`, `src/features/store.py`, `src/features/engineering.py`.
Schedule: `.github/workflows/feature_pipeline.yml` (every hour at minute 17 UTC).
Tests: `tests/test_store.py`, `tests/test_engineering.py`, `tests/test_pipeline.py`.

## What one run does

1. **Fetch** the raw tables for the last 24 hours plus a 48-hour warm-up (Phase 1 clients).
2. **Read** the raw values already stored for that window from `raw_observations`.
3. **Merge** stored and fresh raw values (rules below) and write the new ones back.
4. **Fuse and impute** (Phase 1), then **compute features** (`engineering.py`).
5. **Check**: exactly one row per hour, no target left empty. Otherwise the run fails (exit code 1).
6. **Upsert** the 24 hourly rows into `weather_features`.

Every run reprocesses the last 24 hours, not just the newest one, so a run that GitHub started
late or skipped is repaired by the next one, and late data is picked up.

## Feature groups (Hopsworks, version 2)

| Feature group | One row per | Primary key | Event time | Rows per year |
|---|---|---|---|---|
| `raw_observations` | value (source, variable, observed hour) | city, source, variable, ts | time | about 400,000 |
| `weather_features` | hour | city, ts | time | 8,760 |

`ts` is the hour start in Unix seconds (UTC). The key always contains the hour: a key of only
`city` would give every row the same key, and each insert would overwrite the last.

Both groups are offline only (`online_enabled=False`): the models read history in batches, and
offline storage has no limits on long text columns.

Table format: **HUDI**. Hopsworks' default (DELTA) writes from the client and needs a library
that only installs on Linux and Apple-chip Macs, so it fails on Windows. With HUDI the client
sends the rows and a Hopsworks job writes them, the same way from a Windows PC and from GitHub
Actions.

When the same key arrives twice, HUDI keeps the row with the larger "precombine" value. That
value must be a plain number: version 1 used the date-time `fetched_at`, and the Hopsworks
merge job crashed comparing it on the second write (`Long.compareTo` in
`shouldKeepNewerRecord`). Version 2 uses whole Unix seconds: `fetched_ts` in
`raw_observations` (the later fetch wins) and `computed_ts` in `weather_features` (the newest
computation wins). Version 1 of both groups only held the first 24 test hours and can be
deleted.

## Raw data rules ("never overwrite raw data with cleaned values")

- Raw values are stored exactly as the source sent them, in long form: one row per value.
  Numbers go in `value`, text (AQICN's dominant pollutant) in `value_str`.
- **Live-only snapshots** (OpenWeather current weather, AQICN) cannot be fetched again later.
  They are written **once**; a later fetch of the same reading never replaces the first one,
  so `fetched_at` keeps the moment we first knew it.
- **Re-fetchable sources** (Open-Meteo, OpenWeather air pollution) are upserted, so a value the
  provider revised replaces the older one.
- Features are always computed from raw values. If a feature bug is found later, the features
  can be rebuilt from `raw_observations` without losing anything.

## Features in `weather_features` (226 columns)

| Family | Columns | Notes |
|---|---|---|
| Key and time | `city`, `ts`, `time`, `computed_ts` | `computed_ts`: when the row was computed |
| Targets | `temp_c`, `humidity_pct`, `precip_mm`, `rain_occurred`, `uv_index`, `wind_speed_ms`, `wind_dir_deg`, `aqi_us` | value at hour t |
| Quality flags | `<target>_imputed`, `<target>_fill` | see docs/imputation.md |
| Other Open-Meteo | `wind_gust_ms`, `dew_point_c`, `cloud_cover_pct`, `pressure_hpa`, `is_day`, `pm2_5`, `pm10`, `no2`, `o3`, `so2`, `co`, `dust` | |
| Second source | `owm_*`, `owm_us_aqi`, `aqicn_*` | empty when not available |
| AQICN as known | `aqicn_aqi_latest`, `aqicn_pm25_sub_latest`, `aqicn_pm10_sub_latest`, `aqicn_latest_age_h` | newest reading **fetched** by hour t, and its age |
| Time | `hour_local`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, sine/cosine of hour, month, day of year | Lahore local time (UTC+5) |
| Lags | `<metric>_lag1h`, `_lag2h`, `_lag3h`, `_lag24h` | 11 metrics |
| Rate of change | `<metric>_chg1h`, `_chg3h`, `_chg24h` | |
| Rolling | `<metric>_mean3h/6h/24h`, `<metric>_std3h/6h/24h` | window ends at hour t |
| Rain totals | `precip_sum3h`, `precip_sum6h`, `precip_sum24h` | |
| Wind components | `wind_u_ms`, `wind_v_ms` | east-west and north-south |

All lags and windows look only backwards. A test changes the future and checks that no
feature of an earlier hour moves.

**Why "AQICN as known".** AQICN readings arrive 5-14 hours late. Fusion stores each one at its
real observation hour, which is right for analysis. But at 10:00 a live forecast only knows
the readings fetched by 10:00, so the model features use `aqicn_*_latest` (as known at hour t)
plus the age of that reading.

## Targets (labels)

The plan suggests writing "the targets for hour t - 24" each hour. We get the same result
without a separate table: the 24-hours-ahead label of hour t is simply the target value in the
row of hour t + 24 in `weather_features`. As soon as the run for hour t + 24 writes its row, the
label for hour t exists. Training (Phase 3 and 5) pairs the rows, and leaves out pairs where
the label hour is imputed. One table means labels can never be duplicated or out of sync, and
the same row is the actual value that Phase 7 compares forecasts with.

## Running it

```powershell
python -m pipelines.feature_pipeline --dry-run      # compute and check, write nothing
python -m pipelines.feature_pipeline --wait         # last 24 hours, wait for Hopsworks
python -m pipelines.feature_pipeline --start 2026-12-01 --end 2026-12-02
```

GitHub Actions: Actions tab -> feature-pipeline -> "Run workflow" runs it by hand.

## Things to watch

- Each insert starts a Hopsworks job; the first one also creates the feature group, which takes
  a few minutes. Job status: Hopsworks UI -> Jobs.
- The schema is fixed (`feature_columns()`), so a source being down never changes the columns.
  Adding a feature later means a new feature group version (`weather_features` v2).
- After 24 hours of hourly runs, compare real usage with the free-tier limits in
  docs/data_sources.md (Hopsworks storage, Actions minutes, API calls).
- GitHub pauses schedules in public repositories after 60 days without a commit.
