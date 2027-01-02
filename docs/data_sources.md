# Data sources

City: **Lahore, Pakistan** (latitude 31.5497, longitude 74.3436). All stored timestamps are **UTC**.
Evidence for everything below comes from `notebooks/00_api_exploration.ipynb` (runs of
2026-11-27, 2026-11-28 and 2026-12-06).

## 1. Design decision: Open-Meteo as the backbone

The brief allows data "from any available sources (e.g. OpenWeather, AQICN)". We use four:

| Role | Source |
|---|---|
| **Targets, history and live data for all six metrics** | Open-Meteo: Forecast API (live), Historical Forecast API (history), Air Quality API (AQI, live and history) |
| Second source, kept as separate features | OpenWeather: Current Weather API and Air Pollution API |
| Regional feature and cross-check | AQICN: nearest live station (Golden Temple, Amritsar) |

**Why.**

1. **No skew between training and live data.** A model trained on one source and fed another at
   forecast time learns the wrong "dialect". The Historical Forecast API is the archive of the same
   weather models the Forecast API serves live, so history and live data match.
2. **The sources disagree a lot.** At the same minute on 2026-11-27: temperature 26.0 °C
   (OpenWeather) vs 22.9 °C (Open-Meteo), humidity 36 % vs 53 %. Mixing them would add errors
   bigger than the forecast error we are trying to reduce.
3. **History is free and long.** Open-Meteo gives years of hourly history with no key.
   OpenWeather's historical weather is paid, and AQICN has almost no free history.
4. **Missed runs can be recovered.** The Forecast and Air Quality APIs return the last days with
   `past_days=2`, so if a scheduled run is skipped, the next run fills the gap. OpenWeather's
   current-weather endpoint and AQICN only return "now", so a missed hour is lost from them forever.
5. **No live Lahore station on AQICN.** The only Lahore station in the AQICN API (US Embassy,
   uid 11765) has had no data since 2025-02-18. Both the city and geo lookups return Golden
   Temple, Amritsar, India (idx 11321), about 50 km away.

**Fusion rule (brief option "keep both as separate features").** Each record has one row per
UTC hour. Open-Meteo columns are the targets. OpenWeather and AQICN values are added as extra
columns with an `owm_` or `aqicn_` prefix. Sources are never averaged together.

**Trade-offs we accept.**

- Open-Meteo values come from weather and air-quality models (the AQI from the CAMS model), not
  from a sensor in a Lahore street. There is no free ground-truth station in Lahore to check
  against, so we measure and report how far the sources disagree instead.
- OpenWeather weather and AQICN have no free history, so they only exist as features from the
  day the hourly pipeline starts. Models trained on the full history cannot use them; they are
  used for cross-checks and for models trained on the recent window.
- AQICN's station is in another city, about 50 km away, and its data arrives about 5-6 hours late.

## 2. The six metrics

| Metric | Target (source and field) | Unit | Live endpoint | History endpoint | Second source (feature) |
|---|---|---|---|---|---|
| AQI | Open-Meteo Air Quality `us_aqi` | US AQI 0-500 | Air Quality API, `past_days=2` | Air Quality API, `start_date`/`end_date` | OpenWeather Air Pollution concentrations (µg/m³); AQICN `aqi` |
| Temperature | Open-Meteo `temperature_2m` | °C | Forecast API, `past_days=2` | Historical Forecast API | OpenWeather `main.temp` |
| Precipitation | Open-Meteo `precipitation` (sum over the preceding hour) | mm | Forecast API | Historical Forecast API | OpenWeather `rain.1h` (missing when dry = 0 mm) |
| Rain probability | Derived: "rain occurred" = `precipitation` ≥ 0.1 mm in the hour; a classifier's probability is the forecast | % | from precipitation | from precipitation | - |
| Humidity | Open-Meteo `relative_humidity_2m` | % | Forecast API | Historical Forecast API | OpenWeather `main.humidity` |
| UV index | Open-Meteo `uv_index` | index | Forecast API | Historical Forecast API | - |
| Wind speed | Open-Meteo `wind_speed_10m` with `wind_speed_unit=ms` | m/s | Forecast API | Historical Forecast API | OpenWeather `wind.speed` |
| Wind direction | Open-Meteo `wind_direction_10m` (modelled as sine and cosine) | degrees | Forecast API | Historical Forecast API | OpenWeather `wind.deg` |

**UV note.** The Air Quality API also returns UV. Over 2026-11-19 to 2026-11-26 it correlated 0.95
with the Historical Forecast UV, but its daily peaks were 0.5-1.0 lower (for example 3.10 vs 4.10).
We use only the Forecast and Historical Forecast pair and never mix the two. The Open-Meteo
archive (ERA5) API returns no UV at all.

## 3. Source details

### Open-Meteo Forecast API (live)
- `https://api.open-meteo.com/v1/forecast`, no key.
- `current` block updates every 15 minutes; `hourly` arrays with `past_days` and `forecast_days`.
- We request `timezone=UTC` and `wind_speed_unit=ms` (the default is km/h).

### Open-Meteo Historical Forecast API (history)
- `https://historical-forecast-api.open-meteo.com/v1/forecast`, no key.
- Same variables as the Forecast API. UV confirmed for 2025-06-01 and 2026-11-19 to 26.
- History depth per variable: see section 4.

### Open-Meteo Air Quality API (AQI, live and history)
- `https://air-quality-api.open-meteo.com/v1/air-quality`, no key.
- `us_aqi` follows the US EPA method with averaging over time (24 hours for PM). That is why
  `us_aqi` was 230 while the hourly PM2.5 was only 62 µg/m³ on 2026-11-27: the index reflects the
  whole smoggy night, not just the current hour.
- No missing values in the last 2 days of a normal run.

### Open-Meteo Archive API (not used for targets)
- `https://archive-api.open-meteo.com/v1/archive`, no key. ERA5-based reanalysis.
- No UV. Returns values up to the current day, but the most recent days are provisional and are
  replaced later. No gaps found in a normal week. Kept as a possible gap-filling fallback.

### OpenWeather Current Weather (live only)
- `https://api.openweathermap.org/data/2.5/weather`, key `OPENWEATHER_API_KEY`, `units=metric`.
- Snapshot of "now"; observation time in field `dt` (Unix, UTC). Observation was about 10 minutes
  old when fetched.
- The `rain` field is missing when it is dry.

### OpenWeather Air Pollution (live and history)
- `https://api.openweathermap.org/data/2.5/air_pollution` and `/air_pollution/history`.
- Concentrations in µg/m³ for CO, NO, NO2, O3, SO2, PM2.5, PM10, NH3, plus OpenWeather's own AQI
  on a **1-5 scale** (not the US scale). History documented from 2020-11-27; 48 of 48 hours
  returned for the last 48 hours.

### AQICN (live only)
- `https://api.waqi.info/feed/@11321/`, key `AQICN_TOKEN`.
- US-scale AQI, dominant pollutant, and `iaqi` values. Pollutant `iaqi` values are **AQI sub-indices,
  not concentrations**; `t`, `h`, `w`, `p` are weather values.
- Timestamps use the station's time zone (+05:30), converted to UTC. Data was 5-6.4 hours old
  when fetched.

## 4. History depth

Checked on 2026-12-06 (notebook section 11, plus a full-range count). "Hours" means hours with a
value out of 24 for that day.

| Source | Variables | First full day | Before that |
|---|---|---|---|
| Open-Meteo Historical Forecast | temperature, humidity, precipitation, wind | 2021-01-01 or earlier | not needed |
| Open-Meteo Historical Forecast | UV index | 2021-03-23 (23 of 24 hours that day, full after) | 2021-01-01: 0 of 24 |
| Open-Meteo Air Quality | PM2.5, PM10 | 2022-08-04 | 2022-08-01: 0 of 24 |
| Open-Meteo Air Quality | US AQI | 2022-08-05 (needs 24 hours of PM2.5 first) | 2022-08-04: 0 of 24 |
| OpenWeather Air Pollution | concentrations | documented from 2020-11-27 | feature only, not a target |

From 2022-12-01 to 2026-12-05, `us_aqi` has **no missing hours** (35,184 of 35,184).

**Backfill window (Phase 3):** from **2022-08-05 00:00 UTC** to the present, about 4 years and
4 months. The brief asks for at least 4 years; every target metric covers this whole window. The
limit is the Air Quality API, which starts in August 2022. Weather goes back further, but we keep
one shared window so all six metrics are trained on the same hours and seasons.

## 5. Common schema (one row per UTC hour)

Built by `src/features/dataset.py` (`build_hourly(start, end)`): raw tables from each client
(`src/ingestion/`) -> fusion (`src/features/fusion.py`) -> imputation (`src/features/imputation.py`).

| Column | Unit | From | Role |
|---|---|---|---|
| `time` (index) | UTC hour | observation time floored to the hour | key |
| `temp_c` | °C | Open-Meteo `temperature_2m` | target |
| `humidity_pct` | % | Open-Meteo `relative_humidity_2m` | target |
| `precip_mm` | mm in the hour | Open-Meteo `precipitation` | target |
| `rain_occurred` | 0/1 | `precip_mm` >= 0.1 | target for rain probability |
| `uv_index` | index | Open-Meteo `uv_index` | target |
| `wind_speed_ms` | m/s | Open-Meteo `wind_speed_10m` | target |
| `wind_dir_deg` (+ `wind_dir_sin`, `wind_dir_cos`) | degrees | Open-Meteo `wind_direction_10m` | target |
| `aqi_us` | US AQI 0-500 | Open-Meteo `us_aqi` | target |
| `wind_gust_ms`, `dew_point_c`, `cloud_cover_pct`, `pressure_hpa`, `is_day` | m/s, °C, %, hPa, 0/1 | Open-Meteo | feature |
| `pm2_5`, `pm10`, `no2`, `o3`, `so2`, `co`, `dust` | µg/m³ | Open-Meteo Air Quality | feature |
| `owm_temp_c`, `owm_humidity_pct`, `owm_pressure_hpa`, `owm_rain_mm`, `owm_wind_speed_ms`, `owm_wind_dir_deg`, `owm_cloud_pct` | as named | OpenWeather Current Weather | feature (live only) |
| `owm_pm2_5`, `owm_pm10`, `owm_no2`, `owm_o3`, `owm_so2`, `owm_co`, `owm_nh3` | µg/m³ | OpenWeather Air Pollution | feature (history and live) |
| `owm_aqi_1_5` | 1-5 | OpenWeather Air Pollution | feature (never mixed with US AQI) |
| `owm_us_aqi` | US AQI 0-500 | computed from `owm_pm2_5`, `owm_pm10` (EPA, 24 h mean) | feature, AQI backup |
| `aqicn_aqi`, `aqicn_pm25_sub`, `aqicn_pm10_sub`, `aqicn_temp_c`, `aqicn_humidity_pct`, `aqicn_dominant`, `aqicn_age_h`, `aqicn_station_idx` | as named | AQICN Amritsar | feature (live only) |
| `<target>_imputed`, `<target>_fill` | flag, rule | imputation | quality flags |

**Fusion rules** (`src/features/fusion.py`): every reading is placed at its observation hour
(UTC), never its fetch hour; two readings from one source in the same hour keep the later one;
sources are never averaged; when the live Forecast API and the Historical Forecast API both
cover an hour, the live value wins (it is what the hourly pipeline sees); future forecast
hours are dropped, so a forecast is never stored as an observation.

**How the backfill uses the sources:** Open-Meteo Historical Forecast and Air Quality for all
hours (downloaded in chunks, once per 6-month batch); OpenWeather Air Pollution history as a
feature; the "now" sources (OpenWeather current weather, AQICN) only exist from the day the
hourly job started, so for older hours those feature columns are empty and flagged as missing.
Models must therefore not depend on them (Phase 5 checks this).

## 6. Free-tier limits

| Service | Limit (as published by the provider; re-check if plans change) | Our expected use |
|---|---|---|
| Open-Meteo | Free for non-commercial use, fair use of about 10,000 calls a day per IP address | 3-4 calls an hour live; backfill: one download per 6-month batch (a few dozen calls in total) |
| OpenWeather (free plan) | 60 calls a minute, 1,000,000 a month | 2 calls an hour |
| AQICN | Free token; fair-use rate limit | 1 call an hour |
| Hopsworks (free plan) | 1 project; project quota 30 GB memory, 6 CPU cores; other quotas apply | Small hourly inserts |
| OpenAI | Paid per token from prepaid credit (about $4) | A few short calls per run with gpt-4o-mini |
| Groq (free) | Per-model rate limits | Fallback only |
| GitHub Actions | Unlimited minutes for public repositories; about 2,000 minutes a month for private ones | Hourly runs: the repository must be public before the hourly schedule starts |
| Streamlit Community Cloud | Free; idle apps go to sleep | Dashboard |

## 7. LLM providers

| Role | Provider and model | Test latency |
|---|---|---|
| Primary | OpenAI `gpt-4o-mini` | about 2.0-2.5 s |
| Fallback | Groq `openai/gpt-oss-20b` | about 0.75 s |
| Last resort | Fixed text template (no LLM) | - |

Groq retired `llama-3.1-8b-instant` in November 2026; the notebook lists Groq's current models
first so retired names are caught early.

## 8. How fresh each source is (live delay)

A forecast made at hour t may only use data that existed at t. Each live source's delay:

| Source | What it is | Delay when the hourly run reads it | Use |
|---|---|---|---|
| Open-Meteo Forecast API | weather-model analysis, updated hourly | about 1 h (the :05 run has the previous hour) | weather targets and features |
| Open-Meteo Air Quality API | CAMS air-quality model, hourly | about 1 h | AQI target and pollutant features |
| OpenWeather current weather and air pollution | current conditions | minutes | second-source features, gap filling |
| AQICN | nearest station (Amritsar, about 50 km) | 5–14 h | regional feature, with its age as a feature ("newest reading known at t") |
| ERA5 (Open-Meteo Archive API) | reanalysis | about 5 days | **not used live**; too late for an hourly forecast |
| METAR for Lahore airport (OPLA) | real airport observations every 30–60 min | under 1 h | **not used**; see below |

Why Open-Meteo and not METAR or ERA5:
- **ERA5** is published about 5 days late, so it can't feed an hourly forecast.
- **METAR** reports are real observations and arrive fast, but they cover only some of the
  metrics (no UV index and no AQI, and precipitation is reported as weather codes rather than
  hourly amounts). Switching the targets to METAR would mean a second history source, its own
  gap checks and a new evaluation; it is noted as future work, as a cross-check for the
  temperature, humidity and wind targets.
- **Open-Meteo** serves the same weather models for the 4-year history (Historical Forecast
  API) and for live data (Forecast API), for every metric, about an hour after the fact.

When a source is late or missing, the features fall back as described in
[imputation.md](imputation.md); the models never see data from after the forecast hour.

