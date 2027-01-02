# AgentWeather: final report

Agentic multi-metric weather and air-quality forecasting for **Lahore, Pakistan**.
10Pearls SHINE Internship, Cohort 10 · Muhammad Hassan Shahzad

> Covers everything the brief asks for: data sources (§2), imputation (§3), model choices and
> results, including proof that every model beats the naive baseline (§5), agent performance
> with alert quality, drift detection and LLM call failures (§6), issues and fixes (§7), and the
> changes made after the mentor review (§9).
> Live dashboard: https://agentweather-m-hassan.streamlit.app/

## 1. Introduction

AgentWeather forecasts six metrics for the next 24 hours: **AQI, temperature, precipitation
(amount and probability), humidity, UV index and wind (speed and direction)**. It runs entirely
on free, managed services and keeps itself up to date without a person:

```mermaid
flowchart LR
  subgraph Sources
    OM[Open-Meteo<br>weather + air quality]
    OW[OpenWeather]
    AQ[AQICN]
  end
  subgraph GitHub Actions
    FP[Feature pipeline<br>hourly]
    TR[Training<br>daily + on drift]
    AG[Agent graph<br>hourly]
  end
  subgraph Hopsworks
    FS[(Feature Store<br>raw, features, targets)]
    MR[(Model Registry)]
    LG[(Forecast Ledger<br>and agent logs)]
  end
  OM & OW & AQ --> FP --> FS
  FS --> TR --> MR
  FS & MR --> AG --> LG
  AG -- drift: issue + retrain --> TR
  LG & FS --> DB[Streamlit dashboard]
```

- **Feature pipeline** (hourly): fetches all sources, fuses them into one row per UTC hour,
  fills gaps using only the past, computes 222 features and stores raw values and features.
- **Training** (daily at 01:43 UTC, and when the Drift Agent asks): six model families per metric
  against a naive baseline; a model is replaced only if the new one is better.
- **Agent layer** (LangGraph, after every feature run): Forecast → Alert → Drift → Weather Report,
  sharing one state that is saved in the Forecast Ledger.
- **Dashboard** ([https://agentweather-m-hassan.streamlit.app/](https://agentweather-m-hassan.streamlit.app/), Streamlit Community Cloud): forecasts, the report, alerts, agent activity,
  monitoring and model insights.

Design documents: [data sources](data_sources.md), [imputation](imputation.md),
[Feature Store](feature_store.md), [EDA](eda_summary.md), [models](model_choices.md),
[agents](agents.md), [drift](drift.md), [dashboard](dashboard.md),
[requirements checklist](requirements_checklist.md).

## 2. Data sources

| Source | Fields used | Role | History |
|---|---|---|---|
| Open-Meteo Forecast / Historical Forecast | temperature, humidity, precipitation, UV, wind speed and direction (+ dew point, cloud, pressure, gusts as features) | **target source** for the weather metrics | from Aug 2022 (4 years 4 months) |
| Open-Meteo Air Quality | US AQI, PM2.5, PM10 | **target source** for AQI | from Aug 2022 |
| OpenWeather Current Weather + Air Pollution | temperature, humidity, rain, wind; pollutant concentrations | second source (features, cross-check, fallback for gaps) | pollution from Nov 2020; weather live only |
| AQICN | nearest station AQI (Amritsar, ~50 km) | regional AQI feature | live only |

**Fusion rule.** One source is the target for each metric (Open-Meteo), so the target never
switches between sources with different biases. The other sources are kept as **separate
columns** and never averaged: OpenWeather reads AQI about 75 points higher than Open-Meteo and
is stuck at 500 in half of winter hours, so an average would be wrong. All times are UTC, and the
AQICN reading keeps its real observation time (it is often hours old). Full detail:
[data_sources.md](data_sources.md).

**How fresh each live source is.** A forecast made at hour t uses only data that existed at t.

| Source | Delay when the hourly run reads it |
|---|---|
| Open-Meteo weather and air quality | about 1 hour (the :05 run has the previous hour) |
| OpenWeather current weather and pollution | minutes |
| AQICN (Amritsar station) | 5–14 hours (its age is a model feature) |
| ERA5 reanalysis | about 5 days: **not used live** |
| METAR (Lahore airport) | under 1 hour, but no UV or AQI and no hourly rain amounts: **not used**, noted as a future cross-check |

Open-Meteo was kept because it serves the same weather models for the 4-year history and for
live data, for every metric, about an hour after the fact (data_sources.md §8).

## 3. Imputation

Only **causal** filling is used: a gap is filled from values that were known at that moment,
never from the future, so training data looks like live data.

| Step | When | Fill with | Why |
|---|---|---|---|
| 1 | gap ≤ 3 h | last known value | weather changes slowly over a few hours |
| 2 | longer gap | same hour on the previous day | keeps the daily cycle (UV is 0 at night) |
| 3 | still empty | second source at the same hour | real data, but biased, so it comes after step 2 |
| 4 | still empty | last known value, however old | last resort, flagged |

Impossible values (humidity above 100 %, negative rain, …) are turned into gaps first. Every
filled value has a flag column naming the rule used, so filled hours can be excluded from scoring.

**Share imputed** (training hours, 26,952): AQI 0.03 % (9 hours); every other metric 0 %.
In addition, 60 hours of December 2022 with near-zero PM2.5 (a source error in the middle of the
smog season) are excluded from training. Detail: [imputation.md](imputation.md).

## 4. EDA highlights

| Finding | Decision |
|---|---|
| AQI has a strong winter smog season (January mean 216 vs April 116) and an evening peak at 18:00 | seasonal and hour-of-day features; validation and test both contain a winter |
| PM2.5 sets the AQI in 99.4 % of hours | PM2.5 and its 24 h mean are key features |
| Temperature 24 h later correlates 0.96 with the same hour today | persistence (naive) is a hard baseline; models must beat it |
| Rain falls in only 7 % of hours | rain probability is a classifier scored with Brier and PR-AUC, not accuracy |
| UV is 0 at night and follows the sun | hour of day and season features; no negative forecasts |
| Wind direction is circular (359° is next to 1°) | modelled as sine and cosine, scored with circular error |
| OpenWeather AQI is biased high | sources kept separate, never averaged |

Figures and numbers: [eda_summary.md](eda_summary.md), `reports/eda/`.

## 5. Model choices and results

**Families** (the brief asks for at least three): naive (value 24 h earlier, the baseline),
climatology, **SARIMAX** (statistical), **Ridge** and **gradient boosting** (classical ML), and an
**LSTM** (deep learning). Each run predicts every hour from +1 h to +24 h; the official score is
at +24 h.

**Split by time** (no shuffling): train Aug 2022 – Aug 2025, validation Sep 2025 – Feb 2026
(model choice), test from Mar 2026 (reported only).

### Results at +24 h

Each cell is RMSE / MAE / R² (lower RMSE and MAE are better).

#### Validation (Sep 2025 – Feb 2026): RMSE / MAE / R²

| Metric | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| US AQI | 25.53 / 18.72 / 0.73 | 36.24 / 27.05 / 0.45 | 24.41 / 17.94 / 0.75 | 20.11 / 14.95 / 0.83 | 20.34 / 14.60 / 0.83 | 20.58 / 15.49 / 0.82 |
| Temperature (°C) | 1.33 / 0.92 / 0.97 | 2.71 / 2.15 / 0.88 | 1.97 / 1.59 / 0.93 | 1.31 / 1.02 / 0.97 | 1.43 / 1.09 / 0.97 | 1.33 / 0.95 / 0.97 |
| Precipitation (mm) | 0.57 / 0.05 / -3.35 | 0.28 / 0.06 / -0.04 | 0.34 / 0.22 / -0.54 | 0.29 / 0.09 / -0.10 | 0.36 / 0.12 / -0.71 | 0.27 / 0.03 / 0.02 |
| Humidity (%) | 7.94 / 5.75 / 0.85 | 12.07 / 10.00 / 0.65 | 8.16 / 6.22 / 0.84 | 7.39 / 5.65 / 0.87 | 7.83 / 6.00 / 0.85 | 7.48 / 5.60 / 0.87 |
| UV index | 0.41 / 0.09 / 0.95 | 0.36 / 0.12 / 0.96 | 0.49 / 0.25 / 0.93 | 0.36 / 0.13 / 0.96 | 0.34 / 0.11 / 0.97 | 0.35 / 0.13 / 0.96 |
| Wind speed (m/s) | 0.85 / 0.62 / -0.28 | 0.97 / 0.82 / -0.70 | 0.91 / 0.77 / -0.50 | 0.72 / 0.55 / 0.07 | 0.77 / 0.60 / -0.06 | 0.73 / 0.57 / 0.03 |

Rain (yes/no): Brier / PR-AUC

| | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| Rain occurred | 0.050 / 0.06 | 0.027 / 0.08 | – | 0.025 / 0.23 | 0.024 / 0.27 | 0.026 / 0.21 |

Wind direction: circular MAE (°)

| | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| Wind direction | 55.9 | 67.1 | 102.5 | 48.6 | 53.0 | 50.3 |

#### Test (Mar 2026 onwards, never used to choose): RMSE / MAE / R²

| Metric | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| US AQI | 30.25 / 20.11 / 0.54 | 34.81 / 27.05 / 0.39 | 27.73 / 18.93 / 0.61 | 23.54 / 17.04 / 0.72 | 24.35 / 17.21 / 0.70 | 24.10 / 17.18 / 0.71 |
| Temperature (°C) | 2.25 / 1.58 / 0.87 | 3.50 / 2.79 / 0.70 | 2.41 / 1.85 / 0.86 | 2.11 / 1.56 / 0.89 | 2.18 / 1.61 / 0.88 | 2.06 / 1.47 / 0.89 |
| Precipitation (mm) | 0.87 / 0.16 / -0.80 | 0.65 / 0.16 / 0.01 | 0.65 / 0.22 / -0.00 | 0.64 / 0.18 / 0.03 | 0.67 / 0.19 / -0.04 | 0.65 / 0.12 / 0.01 |
| Humidity (%) | 10.70 / 7.50 / 0.75 | 12.56 / 9.66 / 0.66 | 9.96 / 7.32 / 0.79 | 9.78 / 7.14 / 0.79 | 9.56 / 6.90 / 0.80 | 9.36 / 6.74 / 0.81 |
| UV index | 0.58 / 0.16 / 0.95 | 0.51 / 0.22 / 0.96 | 0.63 / 0.34 / 0.94 | 0.50 / 0.20 / 0.96 | 0.50 / 0.20 / 0.96 | 0.47 / 0.19 / 0.97 |
| Wind speed (m/s) | 1.13 / 0.84 / -0.42 | 1.01 / 0.83 / -0.13 | 0.94 / 0.75 / 0.02 | 0.88 / 0.68 / 0.15 | 0.91 / 0.71 / 0.09 | 0.88 / 0.69 / 0.15 |

Rain (yes/no): Brier / PR-AUC

| | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| Rain occurred | 0.131 / 0.17 | 0.079 / 0.26 | – | 0.077 / 0.32 | 0.077 / 0.35 | 0.079 / 0.26 |

Wind direction: circular MAE (°)

| | naive | climatology | sarimax | ridge | gbm | lstm |
|---|---|---|---|---|---|---|
| Wind direction | 57.5 | 60.5 | 72.8 | 48.4 | 51.2 | 52.3 |


### Selected models

| Metric | Chosen | Better than naive (validation) |
|---|---|---|
| US AQI | Ridge | 21 % lower RMSE |
| Temperature | Ridge | 1 % (persistence is very strong) |
| Precipitation | LSTM | 53 % lower RMSE |
| Rain probability | Gradient boosting | Brier 0.024 vs 0.050 |
| Humidity | Ridge | 7 % |
| UV index | Gradient boosting | 17 % |
| Wind speed | Ridge | 15 % |
| Wind direction | Ridge | 49° vs 56° circular MAE |

All chosen models also beat naive on the test months. The table shows the validation winners;
the daily registry update picks on the newest 180 days, so the production family can differ (the
dashboard shows the family and version behind every forecast). The registry keeps a model until a new one
is **at least 1 % better on the same recent window**, so production does not flip-flop on noise.
Every decision is logged in the `model_promotions` feature group.

### Do the models beat the naive baseline? Yes, every metric

The promotion rule (`decide()` in `src/training/registry.py`) **refuses any model that does not
beat naive**, so a production model can never be worse than "same as 24 hours ago". The check is
repeated every day on the newest data.

**Test months (Mar 2026 onwards, never used for choosing)**, error of the chosen model vs naive:

| Metric | Score | Naive | Chosen model | Improvement |
|---|---|---|---|---|
| US AQI | RMSE | 30.25 | 23.54 | 22 % |
| Temperature (°C) | RMSE | 2.25 | 2.11 | 6 % |
| Precipitation (mm) | RMSE | 0.87 | 0.65 | 25 % |
| Rain probability | Brier | 0.131 | 0.077 | 41 % |
| Humidity (%) | RMSE | 10.70 | 9.78 | 9 % |
| UV index | RMSE | 0.58 | 0.50 | 14 % |
| Wind speed (m/s) | RMSE | 1.13 | 0.88 | 22 % |
| Wind direction | circular MAE | 57.5° | 48.4° | 16 % |

**Latest training (1 Jan 2027, newest 180 days; each model then refit on all data)**, production model vs naive:

| Metric | Production model | Score | Naive | Production | Improvement | MAE | R² |
|---|---|---|---|---|---|---|---|
| US AQI | gradient boosting | RMSE | 32.81 | 24.67 | 25 % | 17.72 | 0.68 |
| Temperature (°C) | LSTM | RMSE | 1.535 | 1.392 | 9 % | 1.06 | 0.96 |
| Precipitation (mm) | Ridge | RMSE | 0.924 | 0.682 | 26 % | 0.18 | 0.05 |
| Rain probability | gradient boosting | Brier | 0.152 | 0.093 | 39 % | 0.14 | 0.13 |
| Humidity (%) | LSTM | RMSE | 7.77 | 6.74 | 13 % | 5.03 | 0.81 |
| UV index | LSTM | RMSE | 0.542 | 0.431 | 20 % | 0.18 | 0.97 |
| Wind speed (m/s) | Ridge | RMSE | 0.925 | 0.724 | 22 % | 0.56 | 0.09 |
| Wind direction | Ridge | circular MAE | 53.7° | 42.8° | 20 % | – | – |

Model changes made by the daily training so far: temperature switched to the LSTM on 14 Dec 2026
(1.5 % better), UV index to the LSTM on 17 Dec (1.6 %), humidity to the LSTM on 19 Dec (1.8 %),
AQI to the LSTM on 22 Dec (1.3 %), then, after the refit change, AQI to Ridge on 30 Dec (2.8 %)
and to gradient boosting on 1 Jan 2027 (1.3 %). On the other days every production model was kept
because no candidate was at least 1 % better. Every production model has beaten naive in every
daily run. Since 30 Dec the deployed model is refit on all data after it is chosen (section 9).

**Explainability (SHAP).** AQI is driven by recent temperature, dew point and humidity (the
winter inversion pattern) and the 24 h PM2.5 average; temperature by its current value and lags;
UV and rain probability by the target's hour of day and the season (rain also by cloud cover).
Since 1 Jan 2027 the deployed models, LSTMs included, are explained after every training and
shown on the dashboard's Insights page (for the LSTMs, inputs are the last 72 hours of each
series: temperature depends most on its own last 72 h and on dew point). The December study's
charts are in `reports/models/shap/`.

## 6. Agent performance

The four agents run after every hourly feature run. Every decision is logged in the Feature
Store: `forecasts` (every forecast with its model version), `alerts`, `reports`,
`agent_state`, `drift_log` and `agent_call_log` (every LLM attempt; failures are the failure log).

### 6.1 Alert quality

Alerts come from 18 fixed rules with published thresholds (US EPA AQI categories, WHO UV
index, PMD heat and cold waves, NOAA heat index, AMS heavy rain, Beaufort wind). The LLM only
writes the advice; the numbers are written by code, and an LLM answer containing a digit is
rejected, so no number can be invented.

Quality is measured by applying the **same rules to what was later observed**: for each issue
hour, a raised hazard confirmed by the observations is a hit, an unconfirmed one a false alarm,
and an observed hazard that was not raised a miss.

**Measured 11 Dec 2026 – 2 Jan 2027** (485 agent runs: 414 ok, 70 "degraded", i.e. forecasts
made but one later step hit an error, mostly a timeout or storage error at Hopsworks, and 1
failed, during the 31 Dec storage errors; 54 weather reports; 361 issue hours whose outcome has
been fully observed):

| Hazard | Hits | False alarms | Misses (issue hours) |
|---|---|---|---|
| Unhealthy air quality (US AQI threshold) | 361 | 0 | 0 |
| Cold wave (≤ 5 °C) | 0 | 20 | 0 |
| Rain likely (rain probability ≥ 0.7) | 0 | 0 | 129 |
| Heavy rain (≥ 7.6 mm in an hour) | 0 | 0 | 24 |

**Precision 95 %, recall 70 %.** Every unhealthy-air period of the winter smog was warned about in
advance, with no false AQI alarm (example: the AQI warning issued on 11 Dec for AQI around 164 the
next night, which was observed). **The 20 false alarms are cold-wave alerts** on the coldest nights
of late December: the forecast minimum reached 5 °C but the observed minimum stayed just above it
(6–7 °C), so by the strict rule they count as false alarms, although the nights were cold.
**All misses are rain.** The rain rule only fires when the model gives rain at least a 70 %
chance; on the light-rain days the predicted chance stayed below that (about 5 rainy days, each
counted in 24 issue hours). This is the known weakness of 24 h rain forecasts from local data
(section 10): the rain model is good on average (Brier about 39 % better than naive) but rarely
confident about single light-rain events. The thresholds were kept fixed and published rather
than tuned on the measurement period.

**Live forecast error at +24 h** (forecasts made by the agents and checked against what happened):

| Metric | Forecasts checked | MAE |
|---|---|---|
| US AQI | 363 | 32.5 |
| Temperature (°C) | 363 | 1.18 |
| Precipitation (mm) | 363 | 0.138 |
| Rain probability | 363 | 0.107 |
| Humidity (%) | 363 | 5.30 |
| UV index | 363 | 0.121 |
| Wind speed (m/s) | 363 | 0.59 |
| Wind direction | 233 | 51.5° |

Temperature, humidity, UV and wind speed stayed close to their validation errors. AQI got clearly
worse during the heavy smog of late December; this is exactly what the model-drift check flagged
(section 6.2). Wind direction improved from 69.8° (to 27 Dec) to 51.5° as calmer days passed.

### 6.2 Drift detection

- **Data drift:** the last 7 days of key inputs are compared with the **same season** in the
  training years (z-score, threshold 2.5). Comparing with the whole training set, or using PSI,
  flagged 30–80 % of normal weeks because Lahore's seasons differ so much; the seasonal z-score
  gave 0–1.5 % false alarms on 66 test weeks, and a synthetic shift scored 3.9–7.6 (detected).
- **Model drift:** the 7-day MAE of the +24 h forecasts divided by the validation MAE
  (threshold 1.5, at least 72 checked forecasts).
- **Action:** a GitHub issue (label `drift`) and a retraining run, at most once per 24 hours.

**Measured 11 Dec 2026 – 2 Jan 2027:**

| Type | Checks | With a score | Drift found | Highest score | Threshold |
|---|---|---|---|---|---|
| Data drift | 3304 | 3304 | 0 | 2.24 | 2.5 |
| Model drift | 3312 | 2332 | 331 | 3.22 | 1.5 |

- **Data drift:** never fired; the highest score (2.24) stayed below the threshold, so no false
  data-drift alarms in 3304 checks.
- **Model drift:** scored from 19 Dec, once 72 checked forecasts existed (before that it reported
  "not enough data" instead of guessing). It fired for **AQI from 24 Dec** (7-day MAE up to 3.2×
  the validation MAE during the smog episodes) and for **wind direction from 25 Dec**.
- **Actions:** the agent opened GitHub issues #1 (AQI) and #33 (AQI and wind direction) and
  started extra training runs, at most one per 24 hours as designed. The retrains of 24–26 Dec kept
  every model unchanged: the deployed models were then fitted without the newest 180 days, so a
  retrain could not learn the smog conditions that caused the drift. **The mentor review pointed
  this out, and since 30 Dec the chosen model is refit on all data** (section 9). The first refit
  retrain switched AQI from the LSTM to Ridge (2.8 % better on the newest 180 days), and the one
  on 1 Jan to gradient boosting (1.3 % better).
- **Issue found and fixed:** at first the agent opened a new issue on every hourly run while the
  drift lasted (31 duplicates in a day). It now checks for an open issue with the same title first
  (ISSUES.md, 24 Dec).

### 6.3 LLM call failures

Order of providers: OpenAI `gpt-4o-mini` → Groq `openai/gpt-oss-20b` → a fixed template, so a
report and alert advice are always written. Each call has a 30 s timeout and 3 attempts with
backoff.

**Measured 11 Dec 2026 – 2 Jan 2027:**

| Agent | Runs | Attempts | Failed attempts | Answered by | Template used | Median latency |
|---|---|---|---|---|---|---|
| Alert | 492 | 492 | 0 | OpenAI 492 | 0 | 3.0 s |
| Weather report | 56 | 65 | 9 | OpenAI 53, Groq 3 | 0 | 5.0 s |

The alert advice never failed in 492 calls. The weather report is longer and stricter (no digits
allowed, a fixed structure), so 9 of 65 attempts were rejected or failed; the retries and the Groq
fallback still produced every report, and the fixed template was **never** needed. In the first test
runs (11 Dec 2026) OpenAI returned the report in the wrong JSON shape; the parser was fixed the same
day (see ISSUES.md). From 2 Jan the report is written on every run (section 9), so these counts
will grow about 24 times faster.

### How to update section 6

GitHub → Actions → **agent-report** → Run workflow. When it finishes, download the
`agent-report` artifact (the same tables are also printed in the run log) and update the tables above.

## 7. Issues and fixes

The full log with dates is in [ISSUES.md](ISSUES.md). The most important ones:

| Issue | Fix |
|---|---|
| No AQICN station in Lahore; the nearest is Amritsar (India) | used as a regional feature only, with its real observation time |
| Hopsworks Delta tables need a library that does not install on Windows | Hudi tables at first; later Delta again, with all writes on GitHub (see the compute-budget row) |
| Hudi rejected a timestamp as the "newest row wins" key; second writes failed | integer second-based key; tables recreated as version 2 |
| Upload channel to Hopsworks sometimes drops | automatic retries with backoff |
| GitHub runs the hourly schedule late or skips runs | two time slots per hour, each run redoes the last 24 hours; an external hourly trigger (cron-job.org, every hour at :05) starts the run, with GitHub's schedule as a backup |
| 4-year backfill: OpenWeather history timed out; a failed write left a hole | 30-day download pieces; a batch counts as done only when features and targets are both saved |
| A source error in Dec 2022 (near-zero PM2.5 in smog season) | detected in the EDA and excluded from training |
| SARIMAX crashed on GitHub's machine | fallback to a simpler seasonal model |
| PSI drift fired most weeks | seasonal z-score (section 6.2) |
| Heat index formula gave 131 °C outside its range | capped at 60 °C, the end of the NOAA chart |
| Model drift found no matching hours on pandas 3 | time conversion that works for every time unit |
| Hopsworks free compute budget at 80 % after two weeks: every Hudi write started a paid Spark job (about 9 per hourly run) | hourly trigger paused; all tables moved to Delta, written directly by the client (no job), append-only with newest-row-wins reads; data copied by `pipelines/migrate_delta.py` (Iceberg was tried first but still used the paid job from GitHub) |
| Delta tables got slower every hour (runs 5 → 60 min in 6 days): delta-rs writes no log checkpoints, so every open replayed the whole log | daily upkeep job: checkpoint, compact, prune, vacuum (no paid job); Hopsworks client pinned to the backend's 5.2 |
| Writes slowed again a few days later (one feature write 13 min): Delta keeps commit-log entries for 30 days by default, so pruning removed nothing | log retention set to 2 days on every table: feature write 796 s → 269 s, hourly run about 65 → 22 min |
| Writes still slowed down within each day (90 s after the upkeep, 800 s by the next morning; two agent runs cut off at 30 min): Delta only checkpoints by itself every 100 commits | checkpoint interval set to 10 on every table: writes stay at about 210–450 s all day |
| The Drift Agent opened a new GitHub issue on every hourly run while drift lasted | it first checks for an open issue with the same title; duplicates closed |
| The free Streamlit app goes to sleep after a stretch without visitors | a scheduled GitHub Actions job opens it in a headless browser every 2 hours and presses the wake-up button if needed |
| Open-Meteo's daily limit (counted per IP, and GitHub runners share IPs) sometimes failed a run | a daily-limit 429 now skips that run cleanly; the next run re-fetches the last 24 hours |
| **Hopsworks outage, 31 Dec 2026:** storage errors (`HdfsObjectStore error`) failed three hourly runs between 00:08 and 02:47 UTC; it showed that a Hopsworks outage would stop forecasts and the dashboard | backup outside Hopsworks (GitHub release): models, full dataset, recent features and latest results; pipeline, agents, training and dashboard switch to it automatically and sync back afterwards ([fallback.md](fallback.md)). The outage didn't affect any score: the test months and validation scores were computed before it, and no hour is missing from the data |
| Retrains after drift changed nothing (24–26 Dec): the deployed model never saw the newest 180 days | the chosen model is now refit on all data before deploying (section 9) |
| The Insights page showed the December study, not the live models | rebuilt around the live models, with SHAP for every deployed model, LSTMs included |

## 9. Changes after the mentor review (30 Dec 2026 – 2 Jan 2027)

| Review point | What changed | Result |
|---|---|---|
| 1. Training always left out the newest 180 days, so retraining on drift couldn't learn the conditions that caused it | The newest 180 days are still used to **choose** the family; the chosen family is then **refit on every labelled hour** before it is registered (`refit_window` in the model metadata; the Drift Agent keeps using the scoring window as its reference) | First refit retrain (30 Dec): every metric refit on 38,580 hours; AQI switched from LSTM to Ridge, then to gradient boosting on 1 Jan |
| 2. No fallback for Hopsworks | A backup on a GitHub release (`fallback-snapshot`): production models, the full dataset, the last 40 days of features, the latest forecast, alerts and report, and the active source. The feature pipeline, agents, training and dashboard switch to it when Hopsworks fails and write the missed hours and agent rows back when it returns. The dashboard shows "Last updated … · Data source: …" on every page | Tested with Hopsworks blocked: the agents forecast all 8 metrics and raised the smog alert from the backup ([fallback.md](fallback.md)) |
| 3. The Insights page was from 10 Dec and didn't match the live models | Rebuilt: live model per metric with RMSE, MAE and R² against naive; SHAP for every deployed model after each training, **LSTMs with SHAP's gradient explainer**; EDA and the December study in their own tabs | Matches the registry after every training |
| 4. "24 h range" was the day's min and max, not the uncertainty | An **80 % range** per metric and hour ahead, from the 10th and 90th percentiles of out-of-sample errors on the newest 90 validation days; shown on each card ("likely 166–226 US AQI") and as a band on the charts | The old min/max line is now labelled "next 24 h: lowest …, highest …" |
| 5. The weather report read like a list of stats and fell behind the numbers | Written as a news forecast (specific headline, lede, the day ahead by morning/afternoon/evening, the air, what to do); generic headlines rejected; rewritten on **every run** | Report always matches the current forecast |
| 6. No live inference | **Run live now** button on the forecast page: fetches fresh data, runs the production models and all four agents in the app, writes nothing; 10-minute shared cooldown | Works with no secrets (Open-Meteo and template); with optional keys uses every source and the LLMs |

## 10. Limitations and future work

- **One target source.** Open-Meteo is itself a model-based product, not a ground station; a
  Lahore ground station with an open API would make the targets more trustworthy.
- **Rain** is rare and hard to predict 24 h ahead from local data only: the rain alert never
  fired on the light-rain days of late December (§6.1). Numerical weather forecasts as features
  would help most here.
- **Temperature** barely beats persistence; adding forecast inputs from a weather model would
  be the next step.
- **Free tiers:** GitHub's scheduler is not exact (an external hourly trigger covers it),
  Hopsworks free projects have limited compute (all writes now avoid paid jobs), and Streamlit
  apps sleep without visitors (a visit every 2 hours keeps it awake).
- **Alert thresholds** are fixed; a local health study could tune them for Lahore. The cold-wave
  rule at exactly 5 °C gave 20 false alarms on nights that ended at 6–7 °C.
- **Forecast ranges** come from past errors, so they don't widen on unusual days; a quantile
  model would make them depend on the situation.
- **The backup** lives on a public GitHub release (fine for public weather data); a private
  store would be needed for anything sensitive.

## Appendix: how to reproduce

See the [README](../README.md): setup, every pipeline, tests and the schedule.
