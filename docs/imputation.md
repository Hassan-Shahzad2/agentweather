# Imputation (filling gaps)

Code: `src/features/imputation.py`. Tests: `tests/test_imputation.py`.

## The one rule behind every other rule: causal only

A gap may only be filled with values from **the same hour or earlier**. A live forecast at
10:00 never knows 11:00, so training data must not either. Filling a gap by drawing a line
between the hour before and the hour after (interpolation) looks harmless, but it copies
information from the future into the past, and the model then looks better in validation than
it will be in real life. The backfill and the hourly pipeline use the same function, so
training and live data are filled the same way.

A test (`test_imputation_never_uses_the_future`) changes only the hours after a gap and checks
that the filled values do not move.

## What counts as missing

| Kind | Example | How it is found |
|---|---|---|
| Missing hour | the API was down, no row for 14:00 | fusion builds a full hourly range, so the hour exists with empty values |
| Null field | the API sent `null` for one variable | value is NaN |
| Impossible value | humidity 120 %, negative rain | outside the valid range below, turned into a gap first |

| Metric | Valid range |
|---|---|
| temp_c | -30 to 60 °C |
| humidity_pct | 0 to 100 % |
| precip_mm | 0 to 300 mm in one hour |
| uv_index | 0 to 20 |
| wind_speed_ms | 0 to 75 m/s |
| wind_dir_deg | 0 to 360° |
| aqi_us | 0 to 500 |

## Rules, in order (temperature, humidity, UV, wind speed, AQI)

| Step | When | Fill with | `_fill` value | Why |
|---|---|---|---|---|
| 1 | gap of 3 hours or less | the last known value | `ffill` | weather changes slowly over a few hours; the simplest causal choice |
| 2 | longer gap | the same hour on the previous day (repeated for gaps over a day, at most 30 days) | `prev_day` | keeps the daily cycle: UV is 0 at night, temperature peaks in the afternoon. A flat copy of 10:00 would put the morning value into the night |
| 3 | still empty (no previous day, e.g. at the very start) | the second source at the same hour (OpenWeather) | `secondary` | real data, but from a source that disagrees by up to 3 °C and 12 % humidity (docs/data_sources.md), so it comes after `prev_day` |
| 4 | still empty | the last known value, however old | `ffill_long` | last resort so the table has no holes; flagged so it can be excluded |

## Special metrics

**Precipitation.** A missing rain value is not the same as "no rain". If OpenWeather has a
value for that hour we use it (`secondary`). Otherwise we put 0 mm and flag it `zero_assumed`:
in Lahore most hours are dry, so 0 is the most likely value, but the flag lets models and
validation ignore these hours.

**Wind direction.** 359° and 1° are both "north", but their average is 180° ("south").
So the direction is turned into sine and cosine, both are filled with the rules above, and
the angle is rebuilt from them. The filled `wind_dir_sin` and `wind_dir_cos` are also kept as
model features.

**AQI.** Open-Meteo `aqi_us` is the target. The second source for step 3 is `owm_us_aqi`,
which we compute from OpenWeather PM2.5 and PM10 with the US EPA method (`src/features/aqi.py`),
so both are on the same 0-500 scale. OpenWeather's own 1-5 index and AQICN's sub-indices are
never mixed into it.

## Flags

Every target gets two columns:

- `<metric>_imputed`: True if the hour was missing or impossible.
- `<metric>_fill`: which rule filled it (`ffill`, `prev_day`, `secondary`, `ffill_long`,
  `zero_assumed`), or empty if the value was observed.

Phase 5 leaves imputed target hours out of validation scores, so models are judged only on
real observations. `python -m src.features.dataset` prints how many hours each rule filled.

## Second-source columns (owm_, aqicn_)

These are features, not targets, so they are **not** filled: an empty value means "no reading",
which is true and useful. OpenWeather weather and AQICN only exist from the day the hourly
pipeline starts, and AQICN arrives 5-14 hours late, so it sits at its real observation hour.

## Limits

- `prev_day` assumes today looks like yesterday. A sudden change (a dust storm, the first
  winter smog) during a long gap is missed.
- `zero_assumed` can hide a rain hour if both sources are down at the same time.
- In the first live hours after a long outage, `ffill_long` values can be days old; they are
  flagged, and the Drift Agent (Phase 7) will see the data quality drop.
- So far Open-Meteo has had no gaps at all (35,184 of 35,184 AQI hours since 2022-12-01;
  every target in the first month of history and the last 3 days observed). The rules are
  mostly insurance for live API outages.
