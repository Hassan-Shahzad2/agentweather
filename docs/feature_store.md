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
6. **Append** the 24 hourly rows to `weather_features` (reads keep the newest row per hour).

Every run reprocesses the last 24 hours, not just the newest one, so a run that GitHub started
late or skipped is repaired by the next one, and late data is picked up.

## Feature groups (Hopsworks, DELTA)

| Feature group | One row per | Primary key | Event time | Rows per year |
|---|---|---|---|---|
| `raw_observations` (v4) | value (source, variable, observed hour) | city, source, variable, ts | time | about 400,000 |
| `weather_features` (v4) | hour | city, ts | time | 8,760 |
| `weather_targets` (v3) | issue hour t | city, ts | time | 8,760 |

Feature View `weather_training` (v3) joins `weather_features` and `weather_targets` on
(city, ts) with an inner join, so only hours that already have a target reach training.

`ts` is the hour start in Unix seconds (UTC). The key always contains the hour: a key of only
`city` would give every row the same key, and each insert would overwrite the last.

Both groups are offline only (`online_enabled=False`): the models read history in batches, and
offline storage has no limits on long text columns.

Table format: **DELTA**, written by **append only** (since 2026-12-13).

- Every write to a HUDI group started a Spark job on Hopsworks ("offline materialization"),
  plus a statistics job: about 9-18 jobs per hourly run (raw, features, targets and the agent
  logs). They used 80 % of the free tier's $10 monthly compute budget within two weeks.
- DELTA groups with `stream=False` are written by the Python client itself (delta-rs), so a write
  starts **no job**. Statistics jobs are switched off too (`statistics_config=False`).
- First try: ICEBERG. Hopsworks 5.2.5 routes ICEBERG writes from *external* clients (GitHub
  Actions) through the same paid job, so it saved nothing; those test groups were deleted.
- delta-rs (`hops-deltalake`) only installs on Linux and Apple-chip Macs. All writes run on
  GitHub Actions; on a Windows PC use `--dry-run`. Reading (dashboard, training) works everywhere.
- Writes only append. A key written again (a re-run hour, a later fetch) gets a second row, and
  every read keeps the newest one: by `fetched_ts` in `raw_observations`, `computed_ts` in
  `weather_features` and `weather_targets`, `written_ts` in the agent logs
  (`newest_rows()` in `store.py`). Same result as an upsert, without rewriting table files on
  every write.
- The Feature View is only a catalogue entry: training reads features and targets with
  `read_features()` / `read_targets()`, which drop the older duplicates first.
- `pipelines/migrate_delta.py` copied all data from the HUDI versions (raw v2, features v2,
  targets v1, agent logs v1, model_promotions v1) to raw/features v4, targets v3, agent logs v3,
  model_promotions v3. Safe to run again: it only copies rows newer than what the new version
  holds. The old HUDI versions can be deleted afterwards.
- The migration also rebuilds the targets of the last 60 days from the stored features and
  rewrites any that differ: one hour (2026-12-10 06:00 UTC) had a stale target because an old
  HUDI write of `weather_targets` had failed while the features were updated.

History: version 1 of raw/features used the date-time `fetched_at` as HUDI "precombine" key,
and the Hopsworks merge job crashed comparing it (`Long.compareTo` in `shouldKeepNewerRecord`);
version 2 used whole Unix seconds. Both are now replaced by the DELTA versions.

## Raw data rules ("never overwrite raw data with cleaned values")

- Raw values are stored exactly as the source sent them, in long form: one row per value.
  Numbers go in `value`, text (AQICN's dominant pollutant) in `value_str`.
- **Live-only snapshots** (OpenWeather current weather, AQICN) cannot be fetched again later.
  They are written **once**; a later fetch of the same reading never replaces the first one,
  so `fetched_at` keeps the moment we first knew it.
- **Re-fetchable sources** (Open-Meteo, OpenWeather air pollution) keep the latest fetch, so a value
  the provider revised replaces the older one.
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

## Targets (labels): `weather_targets`

`src/features/targets.py`. For each issue hour t: `target_<metric>` = the metric at t + 24 h,
for `aqi_us, temp_c, precip_mm, rain_occurred, humidity_pct, uv_index, wind_speed_ms` and wind
direction (`wind_dir_sin`, `wind_dir_cos`, `wind_dir_deg`). Each row also has `target_time`
(t + 24 h) and the imputation flags of the target hour (`target_<metric>_imputed`,
`target_any_imputed`), so training can leave out or down-weight labels that were filled in.

- Built from the same hourly table as the features, on a complete hourly index (a gap raises
  an error instead of silently pairing the wrong hours).
- The newest 24 hours have no row: their future has not happened yet (forecast only).
- Each hourly run writes the targets that became known in that run (issue hours t - 24 ...);
  re-runs upsert the same keys, so labels are never duplicated.
- `check_targets` re-checks 20 random rows: target(t) must equal the value at t + 24 h.

A separate table (instead of pairing rows at training time) keeps the brief's
feature-group/label split visible in Hopsworks and lets the Feature View do the join.

## Backfill (Phase 3)

`pipelines/backfill.py` runs the **same** `compute()` as the hourly job over 2022-08-05 -> now,
so training and live data come from one code path.

- The window is cut into calendar months, written in batches of 6 months (one download per
  batch, then each month is computed from it). Batches are written one after another, and the
  hourly job and the backfill share one GitHub concurrency group, so two writers never commit to
  the same table at once.
- Resumable: a batch whose hours are all stored already is skipped.
- Months within the last 7 days also merge the stored live snapshots (OpenWeather now, AQICN).
- At the end it creates the Feature View `weather_training`.
- `--check` validates the store: no duplicate or missing hours, targets equal the value 24 h
  later (200-row spot check), and the share of imputed hours per metric.

```powershell
python -m pipelines.backfill --dry-run --start 2026-11-01   # quick test, writes nothing
python -m pipelines.backfill                                # full 4+ years
python -m pipelines.backfill --check                        # validate
```

GitHub Actions: Actions -> backfill -> "Run workflow" (inputs: start, end, batch size,
check only). It shares the `feature-store` lock with the hourly job, so they never write at
the same time.

## Running it

```powershell
python -m pipelines.feature_pipeline --dry-run      # compute and check, write nothing
python -m pipelines.feature_pipeline --wait         # last 24 hours, wait for Hopsworks
python -m pipelines.feature_pipeline --start 2026-12-01 --end 2026-12-02
```

GitHub Actions: Actions tab -> feature-pipeline -> "Run workflow" runs it by hand.

## Things to watch

- Inserts into the DELTA groups start no Hopsworks job (written directly by delta-rs). The
  first insert creates the feature group, which takes a few minutes.
- **Delta upkeep (daily, `pipelines/maintain_store.py`, workflow `maintain-store`):** delta-rs
  writes no log checkpoints, so every open replays the whole commit log and each hourly write
  made the next open slower (a run took 5 min on 13 Dec, 35-60 min by 19 Dec, and the agents
  job began hitting its 30-minute limit). The upkeep writes a checkpoint, compacts the small
  files, prunes the covered log entries and vacuums unreferenced files (one week kept). It runs
  on GitHub's machine and starts no paid job. First run (19 Dec): every table went to 1-2
  files. Writes still slowed down again (13 min each by 22 Dec): Delta keeps old log entries
  for 30 days by default, so the prune removed nothing and every write still listed the whole
  log over HDFS. The upkeep now also sets `delta.logRetentionDuration` to 2 days on every
  table (22 Dec): the feature write went from 796 s to 269 s and a whole hourly run from
  about 65 to 22 minutes. Writes still slowed down during each day (90 s after the upkeep, 800 s
  the next morning) because delta-rs only checkpoints by itself every 100 commits; the upkeep
  now also sets `delta.checkpointInterval` to 10 (25 Dec).
- The schema is fixed (`feature_columns()`), so a source being down never changes the columns.
  Adding a feature later means a new feature group version (`weather_features` v2).
- After 24 hours of hourly runs, compare real usage with the free-tier limits in
  docs/data_sources.md (Hopsworks storage, Actions minutes, API calls).
- GitHub pauses schedules in public repositories after 60 days without a commit.
- GitHub's free scheduler runs late or skips runs. In the first days the hourly schedule ran
  only about twice a day, so the workflow now has two slots (minutes 17 and 47). Nothing
  re-fetchable is lost (each run redoes 24 hours), but live snapshots (OpenWeather current,
  AQICN) are only captured when a run happens.
- Exact schedule (in use): an outside scheduler, cron-job.org (free, every hour at :05), calls
  GitHub's "workflow_dispatch" API every hour:
  `POST https://api.github.com/repos/<owner>/agentweather/actions/workflows/feature_pipeline.yml/dispatches`
  with body `{"ref":"main"}` and a fine-grained token limited to this repository with only
  "Actions: read and write". The token lives only in that scheduler, never in the repo.

## Backup outside Hopsworks

Every run also keeps a copy of the models, the full dataset, the recent features and the latest
agent results outside Hopsworks, and switches to it automatically when Hopsworks fails. See
[fallback.md](fallback.md).

